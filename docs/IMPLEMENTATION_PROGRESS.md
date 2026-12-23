# xRAG execution progress

Work began from `bbb9b951e98fed1ca8aa1a4380ee52c7672b3bbd`. The foundation was pushed as `00a7d0b` on `codex/xrag-foundation`. This release completes the local implementation portion of the [plan](plans/xRAG_Action_Plan.md). The user explicitly limited evaluation to available free quota and requested local checks without deployment. PR Sentinel remains outside this repository's scope.

| Area | Delivered | Evidence |
| --- | --- | --- |
| Baseline and cleanup | Original reports/split retained; agent retired; unused prototypes archived | Baseline manifest, regression tests, authenticated 410 |
| Contracts | Active v1 document/passage/span/claim/verdict/answer/snapshot and experiment requests | Exported schemas/examples; publication invariant tests |
| Ingestion and migration | Exact pages, tokenizer/character limits, provenance/version metadata, transactional additive migration | Dense-token/Unicode/legacy/rollback tests |
| Persistent embeddings | Actual weights/config fingerprint, deduplicated vector cache, incremental ingestion and restart mapping | Cache, invalid-vector, identity and restart tests |
| Claim verification | Structured multi-span draft, exact alignment, deterministic checks, Decimal arithmetic, LLM/NLI comparison | Permanent traps, all-attempt development reports |
| Publication | Supported claims only; partial/unmet facets; failed infrastructure separate from abstention | API/contract and local browser checks |
| Evidence UI | Claims, withholding/conflict diagnostics, source pages, applicability, filters and saved-answer links | Local fixture browser workflows and production build |
| Retrieval comparisons | Dense, hybrid FTS5/RRF and research cross-encoder | 60 attempted cases per variant; dense remains default |
| Saved-answer experiments | Two asynchronous exact SHAP modes, fixed excluded context, persisted progress, interruption recovery | Snapshot/queue/failure tests and local browser checks |
| Reproduction and local operations | Clean isolated environment, dependency constraints, auth/limits/logging/warm-up, container CI recipe | 147 offline tests; local live HTTP smoke; release report |

## Acceptance boundaries

The executable local features are implemented. Research acceptance is **qualified**, not complete: the new 60 cases are self-authored development data, not independently adjudicated validation/holdout. The proposed 180-case grouped suite, independent human answer-quality review, representative three-repeat provider stability study, and user-benefit study remain open. Retrieval comparisons do not establish downstream quality for every retrieval mode.

Free-quota provider checks include a full development replay with five unavailable protocol results and a separate corrected-protocol follow-up. Both are retained; the follow-up is not presented as a full rerun. See [the release report](RELEASE_REPORT.md) for denominators and limitations.

No cloud/HTTPS deployment was attempted, as instructed. Local Docker could not run because its Linux daemon was unavailable; CI includes container build, auth/upload and persistence-after-restart checks. Optional HTTPS files are preparation only. No user corpus or unrelated interview documents were committed.
