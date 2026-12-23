# xRAG: implementation plan

**Purpose:** answer questions from a bounded document collection, expose supporting evidence for every published factual claim, and separately measure how retrieved passages influence the generator.

**First supported domain:** English, text-based policy and technical documents with explicit statements, identifiers, dates and small amounts of arithmetic. Preserve the existing PDF/TXT scope. Scanned documents, complex tables, unrestricted web truth verification and multi-tenant hosting are later extensions.

## 1. Architecture decisions

Keep FastAPI, React, SQLite and FAISS initially. The existing single-workspace design is adequate for a portfolio release. Remove the LangGraph router and the agent toggle from the supported path. Retire obsolete trustworthiness/heuristic-confidence modules from the import surface; archive useful experiments outside the application package. Check imports before deletion and preserve existing data through versioned migrations.

```mermaid
flowchart TD
    D[Document version and provenance] --> I[Parse, tokenize, persist chunks and vectors]
    I --> R[Retrieve, fuse and optionally rerank]
    Q[Question and requested date or scope] --> R
    R --> G[Generate atomic claims with evidence candidates]
    G --> V[Validate spans, entities, quantities and semantic support]
    V --> P[Apply answer and abstention policy]
    P --> U[Answer with claim and evidence cards]
    P --> A[Saved answer and immutable evidence snapshot]
    A --> X[Optional asynchronous source-intervention experiment]
```

The publisher owns displayed text. It must not add new factual prose after verification. Verification timeout is an unavailable check, not a supported claim. Source influence, logical support, source authority and external factual truth remain different fields.

## 2. Core data contracts

Use typed models and a versioned API response. Keep complete internal evidence records even when the UI displays a shortened form.

| Record | Required fields |
|---|---|
| Document version | `document_id`, `version_id`, content digest, filename, title, extraction version, imported time, optional effective-from/to, jurisdiction/scope, supersedes relation and provenance for manually supplied authority metadata |
| Passage | Stable chunk ID, document/version ID, page, section, offsets into retained page text, token count, text digest, tokenizer/embedding versions |
| Evidence span | Passage ID, start/end offsets, exact quote and evidence role; offsets validated against the stored text version |
| Claim | Claim ID, atomic text, type (`direct`, `comparison`, `derived`), evidence list and requested-question facet |
| Verification | `supported`, `contradicted`, `insufficient_evidence` or `verification_unavailable`; reason, relevant spans, deterministic checks, verifier identity/version and raw diagnostic scores |
| Answer | Original question, evidence snapshot ID, verified published claims, withheld-claim diagnostics, status (`answered`, `partial`, `abstained`, `failed`), unmet facets, usage and stage timings |
| Influence experiment | Saved answer ID, source grouping, fixed/excluded context, coalition outputs, score definition, model settings, calls, time and explanation diagnostics |

Do not infer document authority from retrieval similarity, an upload date or an LLM's opinion. Effective dates must come from supplied metadata or traceable text. Unknown authority stays unknown.

## 3. Work packages

### X0. Freeze and simplify the supported path

**Changes:** capture the current report and configuration; remove agent mode from `backend/agent.py`, `/agent/query`, `frontend/src/App.jsx` and dependency lists. Keep a deprecation note if removing the endpoint breaks a known client. Move unused legacy scoring modules to an experiment/archive location after dependency inspection. Separate generation, verification, publication policy and explanation services so each has a testable contract.

**Acceptance:** a clean install can upload, ask, inspect citations and refuse without LangGraph; regression behavior is preserved except intentional API changes. No retired heuristic is described as calibrated confidence.

### X1. Make ingestion reproducible and incremental

**Changes:** replace word-window chunking with tokenizer-aware boundaries using the configured embedder's actual sequence limit, including special tokens. Preserve paragraph/page/section boundaries and character alignment into stored extraction text. Add versioned migrations for document metadata and vectors. Persist vectors with model/config fingerprints; embed new/changed chunks once and rebuild FAISS snapshots from persisted vectors rather than re-embedding the entire corpus after every upload. Stage ingestion and atomically publish a new corpus revision.

Store original extracted page text so quotes can be checked against immutable source content. Use normalized text for search while retaining an alignment map; aggressive normalization must not silently change evidence offsets. Identical text in different documents keeps separate provenance even if the embedding cache is shared. Delete/update operations must invalidate the right revision and cached answer/explanation records.

**Acceptance:** token-dense examples are not silently truncated; one changed document does not re-embed unrelated chunks; failed ingestion leaves the old revision usable; restart rebuilds the same vector-to-passage mapping. The existing SQLite source-of-truth principle remains intact.

### X2. Build a claim verification vertical slice

**Changes:** extend `generation/generator.py` to return atomic claims with multiple evidence references. Build `verification/spans.py`, `verification/quantities.py`, `verification/semantic.py` and `verification/policy.py`. Rework the current `service.py` validator into these explicit stages.

1. Verify source IDs, offsets and exact quote alignment.
2. Check entities, quantities, units, dates, negation cues and comparisons when a supported deterministic rule applies. Passing such a rule is not semantic proof; ambiguous cases proceed to verification.
3. Evaluate each claim against its cited evidence, including combined passages, using one constrained semantic verifier. Compare an NLI-based verifier and an LLM verifier on development/validation data before selecting the first supported implementation. Do not average unrelated scores into a trust percentage.
4. Search a bounded set of alternative relevant passages for conflicting evidence. Check applicability and version metadata. Distinguish an unresolved source conflict from an unsupported claim.
5. For derived arithmetic, require structured operands, units and referenced evidence. Recompute using application code; the model cannot establish correctness by merely writing the result.
6. Apply publication policy. Supported claims may be published. Contradicted or insufficiently supported claims are withheld. A partially answered question explicitly lists unmet facets. If nothing useful can be supported, abstain. Infrastructure errors remain failures rather than evidence-based abstentions.

At most one optional repair generation may use verifier feedback during the initial release; it is reverified and fully metered. Keep it disabled in the first baseline comparison so verification benefit is isolated from regeneration benefit.

**Acceptance:** permanent cases cover the previously accepted negation, swapped entities, wrong units, dates, comparison reversal, fabricated quote, joint evidence, arithmetic error and verifier timeout. The UI cannot describe a claim as supported merely because its quote exists.

### X3. Improve retrieval through controlled comparisons

**Changes:** retain dense retrieval as baseline. Add lexical search using SQLite FTS5/BM25 where the runtime supports it, fuse candidate rankings with reciprocal rank fusion, then evaluate a small cross-encoder reranker as a separate component. Retrieve more candidates than fit in final context; pack a bounded, diverse evidence set with neighboring passages when needed for qualifiers. Apply trusted scope/version constraints before retrieval where possible. Do not treat every superseded document as irrelevant: historical questions may require it.

Run dense-only, dense-plus-lexical and fused-plus-reranker comparisons. Cache only with keys that include corpus/version/filter/model settings. Any future authorization filtering must occur before returning evidence and must not be implemented as a cosmetic UI filter.

**Acceptance:** report support-evidence recall and ranking on identifiers, policy conflicts and multi-passage questions, plus downstream support precision and latency. Keep a reranker only if the improvement is useful. A low Precision@5 on a corpus with one relevant passage is not by itself a reason to force five relevant passages or relabel the dataset.

### X4. Redesign explanations around a saved answer

**Changes:** return the verified answer promptly and run expensive interventions through `POST /answers/{id}/explanations` with a job/status endpoint. Keep it a bounded single-process worker initially; persist job state and mark interrupted work incomplete after restart. Do not require Redis or a distributed queue for this release. Store the answer's original passage snapshot so later ingestion changes cannot alter the explanation's inputs.

Provide two clearly named experiment modes:

- **Generator sensitivity:** regenerate under source subsets and measure answer changes, refusals, contradictions and claim retention. Preserve the existing semantic-retention score as one diagnostic. Report source/claim outcomes alongside cosine similarity.
- **Claim support attribution:** hold an original claim fixed, vary available evidence, and explain the verifier's support score. This explains the verifier under that intervention, not the generator's hidden reasoning or factual truth.

Use exact SHAP for at most four passage/group features. For a full-context experiment, the explained answer must have used those same features. If explaining a subset of a larger context, hold excluded passages fixed and explicitly label the result conditional attribution; never silently rerun retrieval at a smaller k and call it an explanation of the original answer. Group redundant passages for a separately recorded group-level experiment when useful.

Record the empty-context policy, full-answer reuse, rejected/refused outcomes and provider nondeterminism. In research runs repeat representative cases three times and report source-rank stability and score variability; do not imply one cached generation estimates the provider's expected behavior. Failed coalition calls invalidate that explanation rather than becoming zero contribution. Keep LIME only as a method-comparison experiment with fit/residual diagnostics and an explicit user benefit.

**Acceptance:** explanation failure leaves the original answer usable; cost/call counts are visible; answer and explanation refer to the same snapshot; the UI never calls attribution a probability of correctness. Known cosine counterexamples remain visible in the report.

### X5. Evaluate, deploy and demonstrate

**Changes:** add a claim/evidence card UI with source navigation, status, applicability/version, conflict details and unmet question facets. Show retrieval diagnostics and influence explanations separately. Use one reproducible deployment with HTTPS, workspace auth, upload limits, stage logs and model warm-up. Record cold versus warm latency and full verification versus explanation latency. Keep the service single-workspace unless multi-user access becomes a real requirement.

**Acceptance:** a clean deployed demonstration handles supported, partial, conflicting, unsupported and provider-failure cases; no raw unverified draft is streamed as an established answer. Publish the release report and failure examples.

## 4. Evaluation protocol

Start with 60 carefully reviewed development questions to build the first slice. Grow to an authored 180-question suite across approximately 30-50 document/version records: 80 development, 40 validation and 60 locked holdout questions. Group document families, paraphrases and shared templates to reduce split leakage. Freeze canonical evidence spans and annotation instructions, not generated answers alone. Preserve the existing 28-question set as historical regression evidence.

Suggested coverage across the full suite: 40 direct support, 25 multi-passage, 25 entity/quantity/negation traps, 25 date/version conflicts, 30 insufficient-evidence questions, 20 irrelevant/adversarial-document cases and 15 derived-answer cases. Categories can receive secondary tags but each case has one primary allocation. These counts are an initial design, not statistical assurance.

Include independently authored material and independent human adjudication where available. A separate document family/repository-derived public corpus can provide a later external transfer test, subject to license and privacy checks. Do not call two paraphrases of the same synthetic policy independent examples.

| Metric | Definition/use |
|---|---|
| Published-claim support precision | Human-supported published factual claims / all published factual claims; audit the denominator for omitted difficult claims. |
| Supported-answer coverage | Answerable questions receiving a sufficiently complete supported answer / answerable questions. Prevent a refuse-everything system from appearing successful. |
| Citation completeness | Published factual claims with all required supporting spans / published factual claims. |
| Contradiction/unsupported detection | Class-wise precision, recall and confusion matrix against annotated claim-evidence labels. |
| Abstention | False refusals on answerable questions and unsupported answers on unanswerable questions. |
| Retrieval | Evidence Recall@k and ranking metrics before generation, including jointly required passages. |
| Cost/reliability | Completion fraction, verifier errors, tokens and p50/p95 stage timings; explanation calls measured separately. |

Compare A: current cited RAG; B: A plus deterministic checks; C: B plus semantic verification; D: C plus improved retrieval; E: optional single repair. Use the same cases and fixed model policy. Report changes in both unsupported publication and useful coverage. Tune thresholds on validation only.

Proposed portfolio-release targets, to freeze before holdout: published-claim support precision at least 95%, supported-answer coverage at least 80% on answerable questions, unsupported answer rate at most 5% on unsupported questions, and 100% exact span alignment for published citations. These are point-estimate engineering targets, not guarantees. Report raw counts and intervals; do not certify 5% risk from a tiny unsupported subset. A failing threshold results in a qualified demo and a recorded failure, not a changed denominator. No latency threshold is fixed until baseline hardware and model costs are measured.

For influence explanations, mathematical SHAP tests are unit tests, while controlled irrelevant/redundant/complementary/conflicting-source experiments test behavioral usefulness. Compare against simple leave-one-out diagnostics. If claiming user benefit, run a small task study where reviewers identify unsupported or conflicting answers with and without the panel; report it as exploratory and separate from accuracy.

## 5. Pull request-sized backlog

| Order | Change | Depends on | Evidence required |
|---|---|---|---|
| X-01 | Baseline artifacts, supported-path cleanup and LangGraph removal | None | Reproducible direct flow |
| X-02 | Typed evidence/claim/answer contracts | X-01 | Schema compatibility and examples |
| X-03 | Versioned source text, offsets and token-aware chunking | X-02 | Alignment/truncation regression cases |
| X-04 | Persist vectors and atomically publish corpus revisions | X-03 | Incremental/restart consistency |
| X-05 | Multi-span generation and deterministic evidence validation | X-03 | False-quote/entity/quantity cases |
| X-06 | Semantic verification and partial/abstention policy | X-05 | Labelled verifier evaluation |
| X-07 | Evidence-first UI | X-06 | End-to-end claim inspection |
| X-08 | Lexical fusion and optional reranker experiment | X-04, X-06 | Component comparison report |
| X-09 | Snapshot-based asynchronous explanation jobs | X-06 | No smaller-k substitution; failure/cost tests |
| X-10 | Frozen evaluation, deployment and documentation | X-07 to X-09 | Release report and demonstrations |

## 6. Defer and reconsider

Defer OCR, broad table understanding, fine-tuning, calibrated global confidence, multi-agent workflows, vector-database migration and multi-tenant ACLs. Revisit OCR/tables when the chosen document domain requires them. Revisit fine-tuning only after a stable benchmark exposes a recurring failure that prompting, retrieval or verification does not address.

The distinctive result should be a measured improvement in supported answers and an honest explanation of source sensitivity. A large collection of unexplained scores would undermine that goal.

## References

- [Reviewed xRAG source](https://github.com/VLNKANNAPPAN/xRAG---Interpretable-RAG/tree/bbb9b951e98fed1ca8aa1a4380ee52c7672b3bbd)
- [Current source-subset target and limitations](https://github.com/VLNKANNAPPAN/xRAG---Interpretable-RAG/blob/bbb9b951e98fed1ca8aa1a4380ee52c7672b3bbd/docs/EXPLAINABILITY.md)
- [Current evaluation results](https://github.com/VLNKANNAPPAN/xRAG---Interpretable-RAG/blob/bbb9b951e98fed1ca8aa1a4380ee52c7672b3bbd/docs/EVALUATION_RESULTS.md)
- [ALCE: correctness and citation quality](https://aclanthology.org/2023.emnlp-main.398/)
- [SHAP exact explainer](https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/explainers/Exact.html)
