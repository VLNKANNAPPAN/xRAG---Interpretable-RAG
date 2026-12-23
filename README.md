# xRAG — document answers with inspectable evidence

xRAG is a local FastAPI/React application for English text-based PDF and UTF-8 TXT documents. It retrieves passages, generates atomic claims, checks exact quotes and deterministic constraints, and runs a semantic verifier before publishing each claim. Answers, evidence snapshots and optional source experiments persist in SQLite.

The active UI uses `POST /v1/query`. Answers are **answered**, **partial**, **abstained** or **failed**. Only supported claims enter the published answer; withheld candidates, conflicting evidence and unmet question facets remain inspectable. Support describes the verifier's assessment of the supplied evidence, not external truth or calibrated confidence.

## Run locally

Use Python 3.12 and Node.js 22.14+. First use downloads the embedding model. Keep one backend worker.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
Copy-Item .env.example .env
# Set GROQ_API_KEY and XRAG_API_KEY in the uncommitted .env.
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [the local app](http://localhost:5173). Enter the workspace key; it stays in memory. The Vite proxy uses `XRAG_BACKEND_URL` when configured. The provider key stays on the server. No deployment is required.

For a fixture-only UI demonstration with no provider calls or model downloads:

```powershell
python -m uvicorn scripts.offline_demo:create_demo --factory --host 127.0.0.1 --port 8765
# In the frontend terminal:
$env:XRAG_BACKEND_URL='http://127.0.0.1:8765'
npm run dev
```

Use workspace key `demo-workspace-key`. The UI labels fixture responses explicitly. This demo uses disposable synthetic data, synthetic embeddings and a fixture verifier; it is not a quality benchmark. Ordinary `XRAG_GENERATION_MODE=extractive` is a legacy excerpt mode and cannot activate the v1 provider path.

## Documents and retrieval

Uploads retain exact extracted page text, character offsets, hashes, document/version IDs and tokenizer/model fingerprints. Token and character bounded chunking checks the actual embedding window, including special tokens; no silent embedding truncation is allowed. Vectors persist and are reused across uploads/restarts when their content and model identity match. Identical passages can share vectors while keeping separate provenance.

Optional dates, jurisdiction, scope and supersession metadata control applicability. Authority and effective dates require traceable provenance; unknown values stay unknown. An as-of filter excludes records without known applicability dates. Neither upload order nor similarity establishes source authority. Old records lacking retained page text must be reuploaded for exact v1 verification. Back up an existing workspace before migration.

Dense retrieval is the default. Hybrid FTS5/BM25 plus reciprocal rank fusion is selectable; a cross-encoder remains a research comparison. See the [release report](docs/RELEASE_REPORT.md) for measured tradeoffs. Scanned PDFs need OCR, which is not implemented; DOCX is unsupported.

## API

All workspace routes use the configured bearer key. This is one shared workspace, not per-user authorization.

| Route | Purpose |
| --- | --- |
| `GET /health` | Public configuration health, without secret values |
| `POST /upload` | Multipart `files`, optional filename-keyed `metadata_json`; 10 files, 10 MB/file, 2000 chunks/batch |
| `GET /documents` | Stored versions and metadata |
| `GET /documents/{version_id}/pages/{page}` | Retained extraction text |
| `DELETE /documents/{version_id}` | Delete version and dependent saved answers/jobs |
| `POST /v1/query` | Verified answer plus immutable evidence snapshot |
| `GET /answers/{id}` | Reopen saved answer |
| `POST /answers/{id}/explanations` | Queue a bounded source experiment; returns 202 |
| `GET /answers/{id}/explanations` | Recent persisted jobs for the answer |
| `GET /explanations/{id}` | Job state, progress, measured results or failure |
| `POST /warmup` | Explicit model warm-up |
| `POST /query` | Deprecated 0.3 baseline, historical quote/number checks |
| `POST /agent/query` | Retired, authenticated 410 |
| `DELETE /reset` | Clear workspace and dependent records |

Example v1 body: `{"query":"How much annual leave?","k":5,"requested_facets":["annual leave"],"retrieval_method":"dense","filters":{}}`. See [contracts](docs/contracts/README.md) and the local `/docs` OpenAPI page.

## Optional source experiments

Experiments run after the answer is saved. **Generator sensitivity** regenerates under source subsets and records claim retention, refusal, contradiction and semantic retention. **Claim support attribution** holds one original claim fixed and varies the verifier's evidence, explaining its supported-verdict indicator.

Exact SHAP supports at most four passage/group features. Excluded context stays fixed and results are labelled conditional. Full-context results reuse the original answer. Failed coalitions invalidate the experiment, preserve known costs and leave the answer usable. Restarted workers mark interrupted jobs incomplete. There is no provider retry, model fallback or automatic repair. Calls/tokens and limitations are visible; attribution is not confidence or hidden model reasoning. Historical LIME comparisons remain in [the earlier method report](docs/EXPLAINABILITY.md).

## Validation

```powershell
python -m pytest -q
python -m scripts.export_contracts --check
python -m scripts.build_development_suite --check
python -m scripts.compare_retrieval --output artifacts/my-retrieval.json
python -m scripts.evaluate_verified --component deterministic --output artifacts/my-rules.json
cd frontend
npm run build
npm audit --audit-level=high
```

Offline tests use controlled embeddings/provider fixtures. Retrieval comparisons use real models. Live evaluation requires an explicit provider-call budget and available quota; it is separate from offline tests. Reports preserve all attempted cases and unavailable checks.

The 60-case development suite is self-authored synthetic data. Independent adjudication, grouped validation/locked holdout, repeated-provider stability experiments and user studies remain unfinished. This is a qualified local demonstration, not a production-readiness or benchmark-generalization claim. See [execution status](docs/IMPLEMENTATION_PROGRESS.md), [release evidence](docs/RELEASE_REPORT.md), [architecture](docs/ARCHITECTURE.md) and [local operations](DEPLOYMENT.md).
