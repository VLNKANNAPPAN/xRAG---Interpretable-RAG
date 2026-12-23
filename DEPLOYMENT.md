# Local operations and deployment preparation

The requested scope is local verification with free provider quota. **No service was deployed.** Optional Docker/HTTPS files are preparation, not a live URL or production-readiness claim.

Use the [README](README.md) for the native setup. The local release used a fresh isolated Python 3.13.1 environment, CPU Torch 2.8.0 and `requirements-lock.txt` constraints; `pip check` passed. CI and Docker use Python 3.12. One backend worker owns SQLite/FAISS and the explanation queue. Default CPU thread limits avoid oversubscribing numerical libraries.

## Workspace data

Stop the backend and copy the entire configured `XRAG_DATA_DIR` before an upgrade. Preserve SQLite sidecar files if present; use SQLite's backup API for a running database. Keep backups private: pages, chunks, answers and experiment snapshots contain document text. Automatic backup/retention is not implemented.

Startup applies additive, transactional SQLite migrations. Original legacy documents/chunks remain available; missing original page text and source metadata are never fabricated. Reupload legacy sources for v1 exact verification. Persisted vectors rebuild FAISS without reembedding unchanged passages when the fingerprint matches. Deletion/reset removes dependent answers/jobs; there is no application trash.

`GET /health` checks HTTP/configuration only. It does not prove provider quota, model access or successful answers. `POST /warmup` or `XRAG_WARMUP=1` loads embeddings explicitly. Model cold start includes download/load/hash work. Requests and query stages log IDs/timing/usage, not prompts or key values.

## Optional local container checks

The local Docker Linux daemon was unavailable during this execution. CI contains an ephemeral build/smoke job with no provider key. It uploads synthetic text with real embeddings, checks auth/page fidelity, saves an explicit provider-configuration failure, restarts the backend and verifies corpus/snapshot persistence. This is testing, not hosting deployment.

```powershell
docker compose config --quiet
docker compose up --build
```

The frontend binds to [localhost:8080](http://127.0.0.1:8080); backend access goes through nginx. Named volumes retain data/model cache. `docker compose down` preserves them. Configure the uncommitted `.env` before running. Never delete volumes containing wanted documents.

`compose.https.yml` and `deploy/Caddyfile` are optional HTTPS preparation requiring a real host/DNS/account. They were not activated. A future remote release needs verified HTTPS, secrets, gateway limits, storage backups, resource budgets and monitoring. The shared workspace key is not multi-user identity or per-document access control.
