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
    GEN --> CHECK[Source ID, exact quote and numeric checks]
    CHECK --> OUTPUT[Cited answer or refusal]
    OUTPUT --> COAL[Optional all-subset LLM evaluation]
    COAL --> EXPL[Exact SHAP and LIME source contributions]
    API --> AGENT[Optional LangGraph tool selector]
    AGENT --> RET
    AGENT --> LIST[List documents]
```

The supported pipeline lives in `store.py`, `service.py`, `generation/generator.py` and `main.py`. Older trustworthiness scores are not passed through as probabilities. Model initialization is lazy and cached. Database transactions close their connections explicitly, which matters for Windows file locking. Source metadata is selected by stable row/position mapping, never by assuming chunk text is unique.

The graph agent makes one provider tool-selection call, executes one of two allowlisted read-only tools, then stops. It has no arbitrary shell/SQL/file-write tool. It does not implement multi-step autonomous planning, conversational memory or MCP integration. A route trace is exposed; private reasoning is not.

Quote checks reject fabricated sources, fabricated quotations and numbers absent from the cited evidence. They do not establish logical entailment, source authority or contradiction resolution. Both the question and source text are explicitly framed as untrusted input. An adversarial document can still mislead retrieval or generation; evaluation includes this case.

This is a single-process, single-workspace application. The in-process lock and SQLite transaction coordinate ingestion within a worker. Multi-worker/multi-host scale, RBAC, per-user document ACLs, per-client rate limiting, OCR, data retention automation and deployment monitoring remain future work. Enforce HTTPS and workspace auth before remote access. Do not expose a workspace containing private documents as a public demo. Upload authorization must include use with the configured external LLM provider.

The word-window chunker can truncate token-dense text at the embedder's token limit; token-aware chunking and document-specific evaluation are future improvements. The entire corpus is embedded during an index rebuild, so large-corpus ingestion is not asynchronous. Request-body size limits should also be set at a gateway; application per-file validation happens after multipart spooling.

Source attribution is now implemented with genuine SHAP and LIME over the validated-answer retention game. See [method, baseline, budgets and tests](EXPLAINABILITY.md). These values do not replace independent correctness evaluation.
