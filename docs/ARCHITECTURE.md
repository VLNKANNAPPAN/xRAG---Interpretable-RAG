# Architecture and boundaries

```mermaid
flowchart LR
    UI[React upload and Q&A] --> API[FastAPI validation and workspace auth]
    API --> PARSE[PDF/TXT parsing and page-aware chunking]
    PARSE --> DB[(SQLite source of truth)]
    DB --> INDEX[Disposable FAISS snapshot]
    API --> RET[Query embedding and top-k retrieval]
    INDEX --> RET
    RET --> GEN[Groq structured claims]
    GEN --> CHECK[Baseline source ID, normalized quote and numeric checks]
    CHECK --> POLICY[Publication policy]
    POLICY --> OUTPUT[Cited answer or refusal]
    OUTPUT --> COAL[Optional all-subset LLM evaluation]
    COAL --> EXPL[Exact SHAP and LIME source contributions]
```

The supported pipeline lives in `store.py`, `service.py`, `generation/generator.py`, `verification/baseline.py`, `publication.py` and `main.py`. `contracts.py` describes the current response and target v1 evidence records. Older trustworthiness scores are not passed through as probabilities. Model initialization is lazy and cached. Database transactions close their connections explicitly, which matters for Windows file locking. Source metadata is selected by stable row/position mapping, never by assuming chunk text is unique.

The one-step LangGraph agent has been retired. Its endpoint returns an authenticated HTTP 410 with migration instructions, and its code is archived outside `backend`. LangGraph is no longer an application dependency.

Baseline quote checks reject fabricated sources, quotations absent after whitespace/case normalization and numbers absent from the cited evidence. They do not establish exact character-span alignment, logical entailment, source authority or contradiction resolution. Publication preserves the baseline all-or-nothing policy and only adds citation markers to accepted text. Both the question and source text are explicitly framed as untrusted input. An adversarial document can still mislead retrieval or generation; evaluation includes this case. Target v1 publication invariants are separate from this baseline; [contract boundaries](contracts/README.md) describe what remains unimplemented.

This is a single-process, single-workspace application. The in-process lock and SQLite transaction coordinate ingestion within a worker. Multi-worker/multi-host scale, RBAC, per-user document ACLs, per-client rate limiting, OCR, data retention automation and deployment monitoring remain future work. Enforce HTTPS and workspace auth before remote access. Do not expose a workspace containing private documents as a public demo. Upload authorization must include use with the configured external LLM provider.

The word-window chunker can truncate token-dense text at the embedder's token limit; token-aware chunking and document-specific evaluation are future improvements. The entire corpus is embedded during an index rebuild, so large-corpus ingestion is not asynchronous. Request-body size limits should also be set at a gateway; application per-file validation happens after multipart spooling.

Source attribution is now implemented with genuine SHAP and LIME over the validated-answer retention game. See [method, baseline, budgets and tests](EXPLAINABILITY.md). These values do not replace independent correctness evaluation.
