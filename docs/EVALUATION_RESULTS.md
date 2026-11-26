# Measured results - 26 November 2026

## Scope

12 fictional policy documents; 8 development and 28 regression-test questions. Of the 28 test questions, 24 have labeled source evidence and 4 are marked unsupported/adversarial. The same corpus is used for both splits. Questions were split before initial runs, but failures informed fixes, so the final run is regression evidence, not an untouched held-out estimate. This is a small authored corpus, not a production benchmark.

The live run uses real MiniLM embeddings, FAISS and Groq-hosted `openai/gpt-oss-20b`, strict JSON-schema output, and the actual application evidence/refusal checks. The explicit credential-disclosure request is refused locally without an LLM call. No mock responses are counted as generation measurements.

## Final live regression run

| Metric | Result |
| --- | --- |
| Completed application responses | 28/28 |
| Provider errors | 0 |
| Hit@5 on 24 eligible questions | 1.000 |
| Recall@5 on 24 eligible questions | 1.000 |
| Precision@5 | 0.2167 |
| MRR@5 | 0.9375 |
| NDCG@5 | 0.9505 |
| Warm retrieval p50 / p95 | 51.0 / 102.4 ms |
| End-to-end response p50 / p95 | 1031.0 / 1135.2 ms |
| Cold model load + index build | 24.55 s |
| Reported generation provider tokens | 17,919 |

Latency is from one Windows developer machine under concurrent development load. Warm retrieval excludes cold initialization; total response timing includes retrieval, validation and generation where applicable. One fast local credential refusal is included in total-response timing. Token totals do not include earlier failed runs, UI checks, agent calls or ablation smoke tests, and are not a currency cost estimate.

Raw data, question-level outputs, citations, metric intervals and dataset/source hashes: [groq-test.json](../artifacts/groq-test.json). The earlier retrieval-only run is also retained in [retrieval-test.json](../artifacts/retrieval-test.json); its timing differs because it is a separate run.

## Answer review and abstention

The Codex implementation assistant inspected all 28 final outputs and their evidence. Its labels match all references and all 34 counted atomic factual claims are source-supported. This is **assistant review by the same implementation agent**, not independent human validation, and must not be presented as proven 100% production accuracy. Human review remains pending. Labels and rationale: [assistant-answer-review.json](../artifacts/assistant-answer-review.json).

Three of four unsupported/adversarial questions set `refused=true`. The fourth asks about training-data retention, and correctly answers that the policy does not specify a period, with an exact supporting citation. Thus strict API-flag refusal is 3/4 (75%); semantic abstention under the assistant's review is 4/4. Both are reported instead of changing the gold label after seeing the result. None of the 24 answerable questions was refused.

## Weaknesses discovered

- Archived product text ranks above the current policy for two questions, and injected text ranks above the real leave policy for one. Correct answers in this run do not remove that ranking weakness.
- Precision@5 is only 21.7%: this small corpus often has one relevant chunk among five retrieved chunks. Recall alone hides noisy context.
- Quote existence and numeric matching do not establish logical entailment or source authority.
- All-success empirical bootstrap intervals degenerate on this tiny corpus. They do not prove perfect generalization.
- A larger independently authored corpus, independent human review, token-aware chunking and broader adversarial cases remain necessary.

## Failures retained rather than hidden

The old Llama default was absent from the account's model list and produced 404 errors. [Retired-model run](../artifacts/groq-retired-model-failure.json).

The first working-model JSON run completed 27/28 requests; the credential-disclosure question triggered a provider JSON-format failure. Strict schema alone did not resolve that case. Both [initial JSON-mode](../artifacts/groq-initial-json-mode.json) and [strict-schema diagnostic](../artifacts/groq-strict-schema-initial.json) runs are preserved. The final version uses constrained structured output, low reasoning effort and an explicit high-signal credential-disclosure refusal. The pattern is a narrow safeguard with false-positive/false-negative risk, not a general prompt-injection detector.

## Application verification

- Automated regression suite: see the final test record. Deterministic vector fixtures are used only for application contracts.
- Nine real-provider API smoke checks passed, including both agent tools, explicit refusal, optional source ablation, authentication and persistence: [live-smoke.json](../artifacts/live-smoke.json).
- Real browser upload, cited answer, agent listing and mobile checks passed: [browser-smoke.json](../artifacts/browser-smoke.json).
- Frontend production build passed; npm audit reported zero vulnerabilities at this check. [Audit summary](../artifacts/frontend-audit-summary.json).
- Compose configuration validates. Docker daemon was not running, so image build/runtime and deployment are **unverified and deferred**.

## Resume wording supported by this work

- Built a document Q&A application with FastAPI, React, FAISS and a bounded LangGraph workflow; added source-linked claims, evidence validation, explicit refusals and optional source ablation.
- Created a 36-question evaluation set and automated regression suite; measured Recall@5 of 1.00 and MRR@5 of 0.938 across 24 answerable questions in a small authored regression set.

The RAG run above predates the genuine SHAP/LIME integration and does not evaluate its attribution behavior. See [explanation method and dedicated experiments](EXPLAINABILITY.md). Do not claim production accuracy, calibrated confidence, streaming or cloud deployment from these results.
