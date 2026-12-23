# xRAG execution progress

Execution started on 2026-12-23 from reviewed revision
`bbb9b951e98fed1ca8aa1a4380ee52c7672b3bbd`. The local and remote `main` matched that
revision before work. This batch follows the first two backlog items in the
[implementation plan](plans/xRAG_Action_Plan.md) and the shared roadmap's direction
to establish the xRAG baseline before expanding the product. PR Sentinel is a
separate repository and was not changed.

## Delivered in this batch

| Item | Result | Evidence |
| --- | --- | --- |
| M0 baseline capture | Secret-free environment/config inventory and fingerprints of the reviewed code, historical reports and dataset | `artifacts/baseline-bbb9b95.json`; original suite: 80 passing tests in `artifacts/baseline-initial-tests.xml` |
| Evaluation foundation | Frozen original 8 development / 28 regression case IDs, evidence-family mapping and annotation protocol | `evaluation/manifest.json`, `evaluation/ANNOTATION_GUIDE.md`; independent adjudication and new holdout remain pending |
| X-01 supported-path cleanup | Removed the agent UI and application LangGraph dependency; retired endpoint returns authenticated 410 with migration guidance | Direct upload/query/citation/refusal test blocks all LangGraph/archive imports in a fresh process |
| X-01 service separation | Generation, historical evidence gate and publication have separate modules; all-or-nothing baseline behavior preserved | Existing generation/refusal/attribution regressions and current API tests |
| X-01 archive | Moved unused scoring, validation, retrieval, database and agent prototypes out of `backend`; Docker context excludes the archive | Import inspection; `experiments/archive/README.md` |
| X-02 contracts | Typed current API with additive version/check labels; target document, passage, span, claim, verification and answer records with exported schemas/examples | `backend/contracts.py`, `docs/contracts/`; CI checks export drift |

The current `/query` API is version **0.3**. It still uses the historical normalized
quote/number gate and does **not** perform semantic verification. The target v1
records are schema groundwork; no endpoint emits verified claims or invents
snapshots/version metadata for old documents. The known negation counterexample
is recorded permanently as a baseline limitation. No database schema or stored
user documents were changed.

## Validation and limits

The final offline suite, retrieval rerun, lint, schema check, Python compilation,
frontend production build and dependency audit are recorded in
`artifacts/implementation-x01-x02-validation.json`. Test and retrieval details are
retained in adjacent XML/JSON artifacts. Historical reports are unchanged. The
retrieval run uses cached MiniLM and FAISS, with `XRAG_LOCAL_MODELS_ONLY=1`; no
provider calls, generation benchmark, verifier evaluation or model fallback was
used. These checks establish compatibility for this batch, not answer correctness.

The existing `.venv` inherits system/user packages. One verification attempt failed
to initialize the FAISS DLL; an isolated import and subsequent suite/retrieval run
succeeded. `pip check` reports inherited `fastmcp-slim`/`mcp` Pydantic and
`sse-starlette` Starlette conflicts, outside the application dependency set. The
Docker CLI is installed but its Linux daemon is not running. A clean environment
or container reproduction remains an open M0 acceptance item; this batch does not
claim that it was completed. Existing CI installs dependencies on fresh Linux
runners and now checks schema exports; its remote result must be inspected after
push.

## Next execution items

1. Complete clean-environment reproduction and record the actual embedding weight/
   tokenizer revision. Author/review the new 60-question development slice, then
   establish grouped validation and locked holdout sets. Historical test cases
   remain regression data.
2. X-03: versioned migrations, retained extracted page text, stable version/passage
   IDs, character alignment and token-aware chunking using the actual embedder.
   Preserve existing SQLite data through migration tests.
3. X-04: persist vectors/config fingerprints and atomically publish corpus revisions;
   verify incremental uploads, ingestion rollback and restart mapping.
4. X-05/X-06: multi-span generation, deterministic checks, labelled semantic-verifier
   comparison and supported/partial/abstained/failed publication policy. Only then
   activate the v1 verified-answer API.
5. X-07 through X-10: evidence-first UI, controlled retrieval comparisons, saved-answer
   asynchronous influence experiments and measured deployment/release evidence.

No new holdout, semantic support metric, deployment, source-authority inference or
portfolio-quality claim is implied by completing this first execution batch.
