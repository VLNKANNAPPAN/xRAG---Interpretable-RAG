"""Single-workspace RAG API. Run one worker; configure auth before remote access."""

import hashlib
import hmac
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from backend.config import DATA_DIR, GENERATION_MODE
from backend.contracts import (
    AnswerDetail,
    DocumentMetadata,
    ExplanationRequest,
    QueryResponse,
    VerifiedQueryRequest,
)
from backend.embeddings.embedder import EmbeddingError, TokenLimitError
from backend.generation.generator import ProviderError
from backend.ingestion.loader import load_document
from backend.service import RagService
from backend.store import Store
from backend.verified_service import VerifiedService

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


def create_app(store=None, generator=None, *, draft_generator=None, verifier=None):
    @asynccontextmanager
    async def lifespan(app):
        # Recover persisted work at process startup without restarting provider calls.
        with get_store().connect() as db:
            db.execute(
                "UPDATE explanation_jobs SET state='incomplete',error='Worker interrupted before completion' WHERE state IN ('queued','running')"
            )
        if os.getenv("XRAG_WARMUP") == "1":
            from backend.embeddings.embedder import embed_texts

            await run_in_threadpool(embed_texts, ["Model warm-up"])
        yield
        if app.state.jobs is not None:
            app.state.jobs.close()

    app = FastAPI(
        title="xRAG - Verified document Q&A", version="1.0.0", lifespan=lifespan
    )
    app.state.store = store
    app.state.generator = generator
    app.state.draft_generator = draft_generator
    app.state.verifier = verifier
    app.state.jobs = None
    app.state.jobs_lock = threading.Lock()
    app.state.store_lock = threading.Lock()

    def get_store():
        with app.state.store_lock:
            if app.state.store is None:
                app.state.store = Store(DATA_DIR)
            return app.state.store

    def get_jobs():
        from backend.explainability.jobs import JobManager

        with app.state.jobs_lock:
            if app.state.jobs is None:
                app.state.jobs = JobManager(
                    get_store(), app.state.draft_generator, app.state.verifier
                )
            return app.state.jobs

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
            "generation_mode": "fixture"
            if os.getenv("XRAG_DEMO_FIXTURE") == "1"
            else GENERATION_MODE,
            "provider_configured": bool(os.getenv("GROQ_API_KEY")),
            "workspace_auth_enabled": bool(os.getenv("XRAG_API_KEY")),
            "api_version": "1.0",
            "verified_path": "/v1/query",
            "demo_fixture": os.getenv("XRAG_DEMO_FIXTURE") == "1",
        }

    @app.get("/documents", dependencies=[Depends(require_access)])
    def documents():
        return get_store().documents()

    @app.post("/upload", dependencies=[Depends(require_access)])
    def upload(
        files: Annotated[list[UploadFile], File()],
        metadata_json: str = Form(default="{}"),
    ):
        if not 1 <= len(files) <= 10:
            raise HTTPException(400, "Upload between 1 and 10 files")
        prepared = []
        try:
            supplied = json.loads(metadata_json)
            if not isinstance(supplied, dict):
                raise TypeError("Expected filename-keyed metadata")
            supplied = {
                name: DocumentMetadata.model_validate(value).model_dump(
                    mode="json", exclude_none=True
                )
                for name, value in supplied.items()
            }
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                422, "metadata_json must map filenames to valid document metadata"
            ) from exc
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
                    try:
                        item = get_store().prepare_document(
                            name,
                            doc["segments"],
                            hashlib.sha256(path.read_bytes()).hexdigest(),
                            supplied.get(name),
                        )
                    except ValidationError as exc:
                        raise HTTPException(
                            422,
                            "Document metadata requires valid dates and traceable authority/effective-date provenance",
                        ) from exc
                    except Exception as exc:
                        raise HTTPException(
                            503,
                            "Document tokenization/model preparation failed; the previous corpus is unchanged",
                        ) from exc
                    if (
                        sum(len(d["chunks"]) for d in prepared) + len(item["chunks"])
                        > 2000
                    ):
                        raise HTTPException(413, "Upload exceeds 2000 chunks")
                    prepared.append(item)
            except HTTPException:
                raise
            except ValueError as exc:
                if isinstance(exc, ValidationError):
                    raise HTTPException(
                        422,
                        "Document metadata requires valid date intervals and traceable authority/effective-date provenance",
                    ) from exc
                raise HTTPException(
                    400, "Document text or token boundaries are invalid"
                ) from exc
            except Exception as exc:
                raise HTTPException(
                    400,
                    "Document could not be parsed; provide a text-based PDF or UTF-8 TXT",
                ) from exc
            finally:
                file.file.close()
        try:
            get_store().add_documents(prepared)
        except EmbeddingError as exc:
            raise HTTPException(
                503,
                "Embedding preparation failed; the previous corpus revision remains available",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                422, "Document version metadata or embeddings are invalid"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                503, "Ingestion failed; the previous corpus revision remains available"
            ) from exc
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

    @app.delete("/documents/{version_id}", dependencies=[Depends(require_access)])
    def delete_document(version_id: str):
        if not get_store().delete_document(version_id):
            raise HTTPException(404, "Document version not found")
        return {"message": "Document version and dependent saved answers removed"}

    @app.get(
        "/documents/{version_id}/pages/{page}", dependencies=[Depends(require_access)]
    )
    def source_page(version_id: str, page: int):
        text = get_store().page(version_id, page)
        if text is None:
            raise HTTPException(
                404, "Retained page text not found; legacy documents require re-upload"
            )
        return {"version_id": version_id, "page": page, "text": text}

    @app.post("/warmup", dependencies=[Depends(require_access)])
    def warmup():
        from backend.embeddings.embedder import embed_texts, embedding_fingerprint

        start = time.perf_counter()
        try:
            embed_texts(["Model warm-up"])
            return {
                "status": "ready",
                "embedding_fingerprint": embedding_fingerprint(),
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "provider_calls": 0,
            }
        except Exception as exc:
            raise HTTPException(503, "Embedding model is unavailable") from exc

    @app.post(
        "/v1/query",
        dependencies=[Depends(require_access)],
        response_model=AnswerDetail,
        responses={503: {"model": AnswerDetail}},
    )
    def verified_query(req: VerifiedQueryRequest):
        if GENERATION_MODE != "groq" and os.getenv("XRAG_DEMO_FIXTURE") != "1":
            raise HTTPException(
                503,
                "Verified generation is disabled in extractive mode; use the explicit offline demo or enable groq mode",
            )
        try:
            detail = VerifiedService(
                get_store(), app.state.draft_generator, app.state.verifier
            ).query(req)
        except TokenLimitError as exc:
            raise HTTPException(
                422, "Question exceeds the embedding token limit; shorten the question"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                503,
                "Answer pipeline could not complete; retry after checking service health",
            ) from exc
        logger.info(
            "answer_id=%s status=%s timings_ms=%s usage=%s",
            detail.answer.answer_id,
            detail.answer.status,
            json.dumps(detail.answer.stage_timings_ms),
            json.dumps(detail.answer.usage),
        )
        if detail.answer.status == "failed":
            return JSONResponse(status_code=503, content=detail.model_dump(mode="json"))
        return detail

    @app.get(
        "/answers/{answer_id}",
        dependencies=[Depends(require_access)],
        response_model=AnswerDetail,
    )
    def saved_answer(answer_id: str):
        saved = get_store().answer(answer_id)
        if saved is None:
            raise HTTPException(404, "Saved answer not found")
        return saved

    @app.post(
        "/answers/{answer_id}/explanations",
        dependencies=[Depends(require_access)],
        status_code=202,
    )
    def explanation_job(answer_id: str, req: ExplanationRequest):
        try:
            job_id = get_jobs().submit(answer_id, req)
            return {"id": job_id, "status_url": f"/explanations/{job_id}"}
        except KeyError as exc:
            raise HTTPException(404, "Saved answer not found") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(429, "Explanation worker is busy; retry later") from exc

    @app.get(
        "/answers/{answer_id}/explanations", dependencies=[Depends(require_access)]
    )
    def saved_experiments(answer_id: str):
        try:
            return get_jobs().list_for_answer(answer_id)
        except KeyError as exc:
            raise HTTPException(404, "Saved answer not found") from exc

    @app.get("/explanations/{job_id}", dependencies=[Depends(require_access)])
    def explanation_status(job_id: str):
        job = get_jobs().get(job_id)
        if job is None:
            raise HTTPException(404, "Explanation job not found")
        return job

    @app.post(
        "/query",
        dependencies=[Depends(require_access)],
        response_model=QueryResponse,
        response_model_exclude_unset=True,
        deprecated=True,
    )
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

    @app.post("/agent/query", dependencies=[Depends(require_access)], deprecated=True)
    def retired_agent_query():
        # Keep an explicit migration response for the existing smoke-script/client.
        raise HTTPException(
            410,
            "Agent mode has been retired. Use POST /query for questions or GET /documents to list files.",
        )

    return app


app = create_app()
