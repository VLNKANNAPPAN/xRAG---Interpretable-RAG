"""Single-workspace RAG API. Run one worker; configure auth before remote access."""

import hmac
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config import DATA_DIR, GENERATION_MODE
from backend.generation.generator import ProviderError
from backend.ingestion.chunker import chunk_documents
from backend.ingestion.loader import load_document
from backend.service import RagService
from backend.store import Store

logger = logging.getLogger("uvicorn.error")


def require_access(authorization: str | None = Header(default=None)):
    key = os.getenv("XRAG_API_KEY", "")
    if key and not hmac.compare_digest(authorization or "", "Bearer " + key):
        raise HTTPException(401, "A valid workspace access key is required")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=10)
    explain_sources: bool = False
    explanation_method: Literal["none", "shap", "lime", "both"] = "none"

    @model_validator(mode="after")
    def explanation_budget(self):
        if self.explanation_method != "none" and self.k > 4:
            raise ValueError(
                "SHAP/LIME explanations require k <= 4 (at most 16 subsets)"
            )
        if self.explanation_method != "none" and self.explain_sources:
            raise ValueError("Choose SHAP/LIME or legacy ablation, not both")
        return self

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be blank")
        return value.strip()


def create_app(store=None, generator=None):
    app = FastAPI(title="xRAG - Source-grounded document Q&A", version="0.2.0")
    app.state.store = store
    app.state.generator = generator

    def get_store():
        if app.state.store is None:
            app.state.store = Store(DATA_DIR)
        return app.state.store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv(
            "XRAG_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(","),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def observe(request, call_next):
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "generation_mode": GENERATION_MODE,
            "provider_configured": bool(os.getenv("GROQ_API_KEY")),
            "workspace_auth_enabled": bool(os.getenv("XRAG_API_KEY")),
        }

    @app.get("/documents", dependencies=[Depends(require_access)])
    def documents():
        return get_store().documents()

    @app.post("/upload", dependencies=[Depends(require_access)])
    def upload(files: Annotated[list[UploadFile], File()]):
        if not 1 <= len(files) <= 10:
            raise HTTPException(400, "Upload between 1 and 10 files")
        prepared = []
        max_bytes = int(os.getenv("XRAG_MAX_UPLOAD_BYTES", "10485760"))
        for file in files:
            name = file.filename or ""
            if (
                not name
                or any(c in name for c in ("/", "\\", "\x00", ":"))
                or name in (".", "..")
            ):
                raise HTTPException(400, "Invalid filename")
            suffix = Path(name).suffix.lower()
            if suffix not in (".pdf", ".txt"):
                raise HTTPException(400, "Only PDF and TXT files are supported")
            try:
                # File bytes never use a user-controlled filesystem path; all temps auto-clean.
                with tempfile.TemporaryDirectory(prefix="xrag-upload-") as temp_dir:
                    path = Path(temp_dir) / ("document" + suffix)
                    size = 0
                    with path.open("wb") as target:
                        while block := file.file.read(65536):
                            size += len(block)
                            if size > max_bytes:
                                raise HTTPException(
                                    413, "File exceeds the upload size limit"
                                )
                            target.write(block)
                    doc = load_document(path)
                    chunks, metadata = chunk_documents(doc["segments"])
                    if sum(len(d["chunks"]) for d in prepared) + len(chunks) > 2000:
                        raise HTTPException(413, "Upload exceeds 2000 chunks")
                    prepared.append(
                        {
                            "id": uuid.uuid4().hex,
                            "filename": name,
                            "chunks": chunks,
                            "metadata": metadata,
                        }
                    )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    400,
                    "Document could not be parsed; provide a text-based PDF or UTF-8 TXT",
                ) from exc
            finally:
                file.file.close()
        get_store().add_documents(prepared)
        return {
            "message": f"Successfully processed {len(prepared)} files.",
            "documents": [
                {
                    "id": d["id"],
                    "filename": d["filename"],
                    "num_chunks": len(d["chunks"]),
                }
                for d in prepared
            ],
        }

    @app.delete("/reset", dependencies=[Depends(require_access)])
    def reset():
        get_store().reset()
        return {"message": "Knowledge base reset."}

    @app.post("/query", dependencies=[Depends(require_access)])
    def query(req: QueryRequest):
        started = time.perf_counter()
        try:
            result = RagService(get_store(), app.state.generator).query(
                req.query, req.k, GENERATION_MODE
            )
            if (
                req.explain_sources
                and not result["refused"]
                and GENERATION_MODE == "groq"
            ):
                from backend.explainability.ablation import source_ablation
                from backend.generation.generator import generate_claims

                result["source_ablation"] = source_ablation(
                    req.query,
                    result["top_chunks"],
                    result["answer"],
                    app.state.generator or generate_claims,
                )
            if req.explanation_method != "none" and not result["refused"]:
                if GENERATION_MODE != "groq":
                    result["explanation_error"] = (
                        "SHAP/LIME explains LLM answers; extractive mode is not supported"
                    )
                else:
                    from backend.explainability.coalitions import (
                        AttributionError,
                        explain_sources,
                    )
                    from backend.generation.generator import generate_claims

                    try:
                        explanation = explain_sources(
                            req.query,
                            result,
                            app.state.generator or generate_claims,
                            req.explanation_method,
                        )
                        result["explanation"] = explanation
                        result["attribution_method"] = req.explanation_method
                        extra_usage = explanation["usage"]
                    except AttributionError as exc:
                        result["explanation_error"] = str(exc)
                        extra_usage = exc.usage
                    for key, value in extra_usage.items():
                        result["usage"][key] = result["usage"].get(key, 0) + value
            result["metrics"]["total_ms"] = round(
                (time.perf_counter() - started) * 1000, 2
            )
            if "source_ablation" in result:
                for row in result["source_ablation"]:
                    for key, value in row.get("usage", {}).items():
                        result["usage"][key] = result["usage"].get(key, 0) + value
            return result
        except ProviderError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/agent/query", dependencies=[Depends(require_access)])
    def agent_query(req: QueryRequest):
        from backend.agent import run_agent

        if req.explanation_method != "none" or req.explain_sources:
            raise HTTPException(
                422,
                "Use /query for source explanations; agent mode has no explanation option",
            )
        try:
            return run_agent(req.query, get_store(), req.k, app.state.generator)
        except ProviderError as exc:
            raise HTTPException(503, str(exc)) from exc

    return app


app = create_app()
