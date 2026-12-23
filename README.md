# xRAG - Explainable, source-grounded document Q&A

A FastAPI + React application for answering questions from uploaded documents with inspectable citations. FAISS retrieves sentence-transformer embeddings; SQLite durably stores chunk IDs, source filenames and page metadata. Groq generates structured claims, and the server checks each cited quote before publishing an answer.

## Implemented

- Text-based PDF and UTF-8 TXT ingestion, page-aware overlapping chunks, bounded uploads and atomic batch persistence.
- Real normalized MiniLM embeddings and FAISS inner-product retrieval. Source identity follows chunk IDs, including identical text in different documents.
- Structured LLM answers with cited evidence, numeric checks, explicit refusals and explicit provider errors.
- Genuine source-level SHAP (`shap.ExactExplainer`) and LIME (`LimeBase`) over measured source-subset LLM answers, with signed contribution charts, SHAP reconstruction checks and LIME local-fit diagnostics. [Method and limitations](docs/EXPLAINABILITY.md).
- Optional legacy leave-one-source-out sensitivity analysis via `explain_sources: true` remains available separately.
- React upload, Q&A, evidence inspection, SHAP/LIME source-contribution dashboard and session-only workspace access key.
- A typed, versioned baseline API, separate evidence/publication stages and target claim-verification contracts. [Execution progress](docs/IMPLEMENTATION_PROGRESS.md) and [contract boundaries](docs/contracts/README.md).
- Dataset-backed retrieval evaluation, live generation evaluation, review support, regression tests and GitHub Actions.
- Docker/Compose configuration for later deployment. No live deployment is claimed.

## Quick start (PowerShell)

Python 3.12 or 3.13 and Node.js 22.14+ are recommended. First model loading downloads MiniLM unless it is already cached. Keep only one backend worker.

```powershell
git clone https://github.com/VLNKANNAPPAN/xRAG---Interpretable-RAG.git
cd xRAG---Interpretable-RAG
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Set GROQ_API_KEY in .env. Never put it in frontend variables.
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. The Vite development proxy forwards `/api` to the backend. `XRAG_BACKEND_URL` can change the development proxy target; `VITE_API_BASE_URL` changes the frontend API base at build time.

`GROQ_MODEL` defaults to `openai/gpt-oss-20b`. Model availability depends on the account and changes over time. The previous Llama default returned 404 during this work. Select a supported text model if your account differs; no silent model fallback hides such failures.

## Configuration and data

See [.env.example](.env.example). Set `XRAG_API_KEY` to protect all workspace data endpoints with a bearer token before remote access. This is a shared workspace key, not multi-user identity or tenant isolation. `/health` is public and reports configuration status without secret values. Local data is in `data/corpus.sqlite3`; deleting it deletes the workspace. Existing legacy `rag_metadata.db` is not automatically migrated or deleted; re-upload source files to populate the new store.

The FAISS index is a disposable in-memory snapshot rebuilt from ordered SQLite rows when the corpus revision changes. This avoids a second independently persisted index drifting from the database, but startup/index rebuild costs grow with corpus size. This is a bounded single-process design, not a horizontally scaled vector database.

`XRAG_GENERATION_MODE=extractive` is an explicitly labeled offline excerpt demo. It is not an LLM answer and is never counted as a successful generation benchmark. `XRAG_LOCAL_MODELS_ONLY=1` prevents model downloads when testing against an existing local cache.

## API

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Health and configuration status |
| `POST /upload` | Multipart `files`; up to 10 files, 10 MB/file and 2000 chunks/batch |
| `GET /documents` | Document IDs, names and chunk counts |
| `POST /query` | `{"query":"...","k":5,"explain_sources":false}` |
| `POST /agent/query` | Deprecated; authenticated HTTP 410 with migration instructions |
| `DELETE /reset` | Clears this workspace; never invoked by the evaluation runner |

The default chunker uses 120 words with 20-word overlap, preserving page boundaries. Word counts are an approximation; unusually token-dense text can still exceed the embedder's token window. Scanned PDFs require OCR, which is not implemented. DOCX is not supported.

`POST /query` returns `api_version: "0.3"` and an explicit `evidence_validation`
label while preserving existing response fields. The retired agent path no longer
loads LangGraph. Use `/query` for document questions and `/documents` to list files.
The target v1 verified-answer schema is documented but is not active yet.

## Explain source contributions

In the question form, select Exact SHAP, LIME or SHAP + LIME. Start with three passages (eight subsets, up to six additional LLM calls). Read the signed source bars, SHAP reconstruction check, LIME fit and actual subset answers. The target is answer semantic retention, not factual certainty.

API example: `{"query":"How many annual leave days?","k":3,"explanation_method":"both"}`. Larger explanation requests are rejected rather than silently truncated. [Full method](docs/EXPLAINABILITY.md).

## Test and evaluate

```powershell
python -m pytest -q
python -m scripts.export_contracts --check
python -m scripts.capture_baseline --output artifacts/my-run-manifest.json
python -m scripts.evaluate --mode retrieval --split test --output artifacts/retrieval-test.json
python -m scripts.evaluate --mode groq --split test --output artifacts/groq-test.json
python -m scripts.evaluate_attribution
cd frontend
npm run build
npm audit
```

The first command uses deterministic synthetic embeddings to verify application contracts without keys or downloads. The second uses the real MiniLM model and FAISS. The third uses the actual provider, evidence checks and refusal path. These are distinct kinds of evidence.

See [SHAP/LIME experiment results](docs/EXPLAINABILITY_RESULTS.md), [evaluation design and interview answer](docs/RAG_TESTING.md), [measured results](docs/EVALUATION_RESULTS.md), [architecture and limits](docs/ARCHITECTURE.md), and [deployment preparation](DEPLOYMENT.md).

## What the checks do not prove

A verbatim quote proves that the text exists, not that it logically supports every generated claim. A numeric match does not verify the relationship between quantities, dates or entities. Neither retrieval similarity, SHAP/LIME source contributions nor source-ablation sensitivity is calibrated answer confidence. Full answer correctness and claim faithfulness require independent review. Prompt separation and read-only tools reduce risk but do not solve prompt injection.

This release does not claim production readiness, benchmark generalization, calibrated uncertainty, cross-encoder reranking, hybrid retrieval, OCR, multi-tenant isolation, token streaming or cloud deployment. Unused backend scoring, validation, persistence, retrieval and agent prototypes are archived under `experiments/archive`, outside the application package and Docker image. Unused dashboard components remain experimental reference. They are not counted as measured capabilities.
