# Local release evidence — 23 December 2026

This release implements the local verified-answer workflow. It is a **qualified development demonstration**. No cloud deployment or paid evaluation was performed. The user requested free-quota checks locally.

## Reproduction and functional checks

A new isolated Windows Python 3.13.1 environment used CPU Torch 2.8.0 and the committed dependency constraints. `pip check` passed. The final **147-test** offline suite is recorded in [release-offline-tests.xml](../artifacts/release-offline-tests.xml); schema/development-suite export checks, fatal-error lint and Python compilation passed. The frontend production build passed; npm audit reported zero vulnerabilities. CI also tests Python 3.12/Linux and containers; its result must be read for the pushed revision.

Local browser checks used explicitly labelled synthetic fixtures, with no semantic-model quality claim. They exercised supported/partial/abstained/failed/conflicting results, exact Unicode source highlighting, both asynchronous experiment modes, answer usability during experiments, and saved-answer permalink/question/job restoration. The final recovery check had no console errors.

The final real-provider [HTTP integration check](../artifacts/release-live-http-facets-fix.json) used real embeddings and a disposable synthetic corpus: authentication, exact CRLF page round trip, answered question, unanswerable abstention and saved response fidelity all passed. It used **3 provider calls / 3,176 reported tokens**. End-to-end totals were 5,570.51 ms and 1,174.16 ms respectively (local observations, not latency estimates).

Two earlier HTTP smoke attempts each failed both generation requests. Their [initial report](../artifacts/release-live-http-smoke.json) and [diagnostic report](../artifacts/release-live-http-diagnostic.json) are retained. The provider rejected an empty `requested_facets` list copied from the input. Draft prompt v3 omits empty caller facets and explicitly requires inferred nonempty facets. A permanent test covers the payload. These failures had no reported token usage; zero reported tokens does not mean zero provider processing.

## Authored-candidate verification comparison

[development_suite.json](../evaluation/development_suite.json) contains **60 self-authored synthetic cases**, 12 families and 26 documents. There are 29 supported candidates and 31 unsupported candidates. Candidate replay supplies the draft and its evidence; it does not measure whether the generator independently produces complete correct answers. No independent human adjudication, grouped validation set or locked holdout exists yet.

| Component | Completed / attempted | Supported among accepted | Supported candidates accepted | Unsupported accepted |
| --- | --- | --- | --- | --- |
| [Historical quote/number gate](../artifacts/release-legacy-development.json) | 60/60 | 21/42 | 21/29 | 21/31 |
| [Exact spans + deterministic rules](../artifacts/release-deterministic-development.json) | 60/60 | 29/47 | 29/29 | 18/31 |
| [NLI, threshold 0.9](../artifacts/release-nli-development.json) | 60/60 | 15/16 | 15/29 | 1/31 |
| [LLM verifier v2](../artifacts/release-llm-development.json) | 55/60 | 29/29 | 29/29 | 0/31 |

NLI used `cross-encoder/nli-deberta-v3-small`; the LLM used Groq `openai/gpt-oss-20b`. LLM replay attempted 47 provider calls, with five unavailable evidence-protocol results retained in the denominator. It also misclassified some contradicted versus insufficient-evidence cases, visible in the confusion matrix. Strong publication precision on these authored cases is not universal semantic correctness.

For LLM v2, the descriptive Wilson 95% intervals are 81.9–96.4% completion, 88.3–100% supported-candidate acceptance precision/coverage, and 0–11.0% unsupported acceptance. Correlated, self-authored development cases do not justify a population guarantee. Human answer quality remains null.

The five protocol failures were `dev-002, dev-018, dev-028, dev-042, dev-049`. Verifier v3 constrains returned source IDs to the supplied context and derives offsets on the server from exact quotes. A separate [seven-case follow-up](../artifacts/release-provider-protocol-followup.json) completed all five prior failures plus two supported controls correctly, using seven calls / 6,611 reported tokens. **This is a selected follow-up, not a complete 60-case rerun of v3.** The prior failures were not overwritten or merged away.

The LLM default is provisional based on useful development coverage; NLI remains an explicit research alternative. Neither is calibrated confidence. Generation and verification using the same model/provider can share errors.

## Retrieval comparison

The [three-variant comparison](../artifacts/release-retrieval-reranker.json) completed 60/60 attempts per variant. Ranking averages use the 49 questions with canonical evidence. Unanswerable questions remain in the report but have no invented relevance target.

| Variant | Evidence Recall@5 | MRR@5 | NDCG@5 | Median retrieval ms |
| --- | --- | --- | --- | --- |
| Dense | 1.0000 | 0.9592 | 0.9625 | 21.58 |
| Hybrid FTS5/RRF | 0.9796 | 0.9150 | 0.9301 | 23.16 |
| Hybrid + MiniLM cross-encoder | 1.0000 | 0.9558 | 0.9656 | 446.47 |

Dense remains the default. The small reranker NDCG change does not justify its observed latency here; it stays outside the supported API default. First reranker use took 29.8 seconds including cold model work. These measurements use one small corpus and do not establish downstream answer-quality improvements. The earlier [dense/hybrid run](../artifacts/release-retrieval-comparison.json) is also retained.

## Accounting and limits

Reports record source-file hashes, dataset fingerprints, package/model identities, settings, raw per-case outputs, timings and known usage. `code_revision` names the base commit while changes were uncommitted; source hashes identify the actual evaluated files. Different intermediate prompt/configuration hashes must not be represented as the final code running a single frozen benchmark.

Across retained live development/smoke reports, provider attempts remained explicitly bounded and used the existing free quota. No paid account upgrade, paid fallback or deployment was requested. The full v2 report records 40,291 tokens on 42 completed calls; known usage on five earlier malformed conflict results was not retained by that intermediate implementation, so its token sum is a lower bound. Current protocol-error tests verify retention of known usage.

The earlier [single end-to-end service run](../artifacts/release-live-end-to-end.json) and [initial six-case provider smoke](../artifacts/release-llm-free-smoke.json) remain historical intermediate evidence. They do not expand the final independent-quality sample.

No 180-case independently adjudicated split, blind holdout, full final-prompt live replay, three-repeat intervention stability study, or user study was completed. Influence results explain measured interventions on a saved context, not hidden reasoning or correctness probability. Bounded alternative retrieval cannot guarantee conflict discovery. OCR, complex tables, tenant isolation, automated backup/retention and production monitoring remain outside this release. The local Docker daemon was unavailable; container build/restart checks are delegated to ephemeral CI, not a hosting deployment.
