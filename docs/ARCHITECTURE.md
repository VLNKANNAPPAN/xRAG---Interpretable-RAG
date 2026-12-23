# Architecture and boundaries

```mermaid
flowchart TD
    UI[React evidence cards] --> API[FastAPI workspace auth and typed requests]
    API --> ING[PDF/TXT retained pages and token bounded passages]
    ING --> DB[(SQLite versions, pages, chunks, vectors, answers, jobs)]
    DB --> IDX[Disposable FAISS snapshot]
    API --> RET[Filtered dense or hybrid retrieval and bounded context]
    IDX --> RET
    RET --> GEN[Atomic structured draft]
    GEN --> SPAN[Exact evidence alignment]
    SPAN --> RULE[Entities, quantities, units and arithmetic rules]
    RULE --> SEM[Semantic verifier and bounded conflict evidence]
    SEM --> PUB[Publish supported claims and explicit unmet facets]
    PUB --> SAVE[Immutable answer and source snapshot]
    SAVE --> UI
    SAVE --> JOB[Optional asynchronous exact SHAP experiment]
```

The active path is `main.py`, `store.py`, `search.py`, `generation/draft.py`, `verified_service.py`, `verification/*` and `explainability/jobs.py`. The deprecated 0.3 path remains in `service.py`, `generation/generator.py`, `verification/baseline.py` and `publication.py` for regression comparisons. The agent returns 410; archived prototypes are outside the application package.

## Persistence and provenance

SQLite is the source of truth. Transactional schema migrations preserve existing documents/chunks and add versions, retained pages, vector cache, answers and jobs. Legacy extraction text and source dates are never invented. A new upload stages all records/vectors, builds a candidate index and commits before publishing the in-memory revision. Failure leaves the prior revision usable. Restart rebuilds FAISS from validated persisted vectors. Text digests and the actual tokenizer, model weights, pooling configuration and package identity key the vector cache.

Passages are slices of raw retained page text; end-exclusive Python character offsets preserve line endings and Unicode. The UI converts code-point offsets correctly for JavaScript highlighting. There is no aggressive normalization requiring an inferred alignment map. PDF extraction preserves what the parser extracted, not the visual layout of the original file. Tables and OCR need separate work.

Filters apply before evidence is returned. Trusted manually supplied applicability metadata is distinct from semantic support and from similarity. Superseded versions remain available for historical questions. Deletion invalidates dependent answers/jobs and unused vectors. Saved answers prevent explanation inputs from changing on later ingestion; deliberate deletion removes dependent saved material.

## Verification and publication

The provider emits structured claims with source IDs restricted to supplied passages. The server derives offsets from unique verbatim quotes. Deterministic rules reject known contradictions and recompute declared arithmetic; passing them still requires semantic verification. The default LLM verifier receives the question, cited evidence and a bounded set of alternative passages, with exact conflict quote validation. An NLI verifier is an explicit research alternative, not a fallback.

The publisher owns displayed text and only joins supported claim text with citation markers. Partial answers list unmet facets. No useful support produces abstention; unavailable infrastructure produces a failed answer when nothing can be published. Known token usage on protocol errors remains metered. Timeouts, provider errors and malformed responses cannot become supported claims. Model retries, automatic repair and silent fallback are disabled.

Bounded retrieval is not exhaustive conflict discovery. Deterministic entity/unit/date rules are intentionally limited, and LLM agreement is not independent truth verification. Prompt framing and schema checks do not solve prompt injection.

## Source experiments

One persisted worker evaluates at most four disjoint groups with exact SHAP. It uses the original source snapshot, generator/verifier settings and the original full-context outcome. Unselected passages remain fixed. Generator sensitivity and fixed-claim verifier attribution have different score definitions and are labelled separately. Jobs record measured coalitions, calls, tokens and failures; failed calls are never zero-valued coalitions. Queue capacity is eight; the orchestration budget is 180 seconds/100 attempts. An in-flight provider call can finish after the budget expires.

This is a single-process, single-workspace CPU application. No distributed queue, tenant isolation, per-document ACLs, gateway rate limiting, automated retention, OCR or horizontal scaling is implemented. The shared key protects the whole workspace. Local logs report IDs, paths, stages, durations and usage without source text or keys. No cloud deployment was performed.
