# Deployment preparation (deployment deferred)

The user deferred deployment. Container files and Compose syntax are included; a built/running image and cloud service have not yet been verified. Do not claim a live deployment on the resume.

## Local Compose

Set `GROQ_API_KEY` and a strong `XRAG_API_KEY` in an uncommitted `.env`, then:

```powershell
docker compose config --quiet
docker compose up --build
```

Open http://127.0.0.1:8080. Only the frontend is published, bound to localhost. Nginx forwards `/api` to the internal backend. Named volumes persist SQLite and the embedding-model cache. `docker compose down` retains those volumes. Do not delete them unless the corpus/cache is disposable.

The backend runs one worker as an unprivileged user. Its health endpoint verifies that the HTTP process is responding; it does not prove a valid provider key, available model, or successful answer generation. After startup, upload a small known document, ask an answerable and unanswerable question, inspect citations, restart the service, and verify the document persists.

## Before a cloud release

Choose a hosting account, CPU/memory allocation and cost budget. A CPU embedding model requires more memory than a simple REST service. Provide persistent storage for SQLite, retain one application process, terminate HTTPS, configure auth and gateway request limits, keep secrets in the host's secret store, and monitor latency/errors/tokens. Put an HTTPS reverse proxy in front instead of publicly binding this local-demo configuration unchanged.

Build/scan the images and rerun the app smoke test in the deployment environment. Test restart, backups, log redaction, access control and model download/cold start. Only then add a live URL to the resume.

Reference: [FastAPI container deployment](https://fastapi.tiangolo.com/deployment/docker/).
