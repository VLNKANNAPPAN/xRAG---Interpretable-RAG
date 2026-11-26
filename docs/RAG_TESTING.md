# How I test a RAG system

## A 60-second interview answer

"I test retrieval, generation and the application separately, and then test the complete workflow. I create a versioned question set with reference answers, relevant source IDs and unanswerable questions. I keep development and test questions separate. For retrieval I measure Recall@k and MRR: did the required evidence appear, and how high did it rank? For generation I assess correctness against the reference answer and faithfulness against the actual retrieved context; those are different. I also check that citations support the claims and that the system refuses unsupported questions without refusing supported ones. Then I test prompt injection, conflicting sources, malformed uploads, provider failures, persistence and concurrency. Finally I measure cold-start and warm p50/p95 latency, errors and token usage. I inspect failed cases before changing chunking, k, prompts or models, and rerun a frozen evaluation. I would not claim the RAG works well just because a few answers look plausible or the vector similarity is high."

## Actual evidence in this repository

The corpus has 12 short fictional policy documents. The versioned question set has 8 development and 28 regression-test questions; 24 test questions have labeled evidence and 4 require abstention. There are paraphrases, multi-document questions, numeric conditions, a superseded document and an injected instruction. Source IDs are chunk-level IDs, not source text hashes. Both sets use the same document corpus; the test split holds out questions, not documents. Test failures informed subsequent fixes, so reruns are regression evidence. This is a small authored evaluation, not an external benchmark or a blind study.

Tests of deterministic behavior use synthetic vectors. Quality evaluation uses actual `sentence-transformers/all-MiniLM-L6-v2` embeddings and FAISS. Do not present mocked-provider tests as measurements of LLM quality.

## Retrieval metrics

For the first k distinct retrieved chunk IDs R and the relevant chunk ID set G:

- Hit@k = 1 if any relevant evidence is retrieved; otherwise 0.
- Recall@k = |R intersect G| / |G|. Important for multi-source answers: one relevant document is not enough if the answer requires two.
- Precision@k = |R intersect G| / k, counting missing result slots as non-relevant. Report k and the denominator convention.
- Reciprocal rank = 1 / rank of the first relevant result, or 0 if none is in the top k. MRR averages it over questions.
- NDCG@k discounts correct evidence appearing lower in the result list. This implementation uses binary relevance.

Example: results [irrelevant, relevant A, relevant B] for two required sources at k=3 give recall 1, precision 2/3 and reciprocal rank 1/2. Unit tests verify this calculation. Unanswerable questions have no gold evidence, so retrieval metrics are undefined for them and they are excluded from these denominators; abstention is tested separately.

We bootstrap question-level metric means with a fixed seed and report the number of eligible questions. On a tiny dataset where every item succeeds, an empirical bootstrap interval can degenerate to [1,1]. That is not evidence of perfect performance on new questions. Larger external datasets and new document domains are needed.

## Generation quality: independent review, not self-scoring

For every live response save the question, reference answer, retrieved chunks, citations, output/refusal, token counts, latency, model, corpus/question hashes and source-code hashes. Inspect the complete report in `artifacts/groq-test.json`.

Reviewers should label:

1. Answer correctness: does it answer the actual question accurately and completely against the reference?
2. Claim faithfulness: divide factual output into atomic claims and count those supported by the retrieved context. Faithfulness = supported factual claims / all factual claims. A context-faithful answer can still be wrong if the source is outdated.
3. Citation support: does each cited passage support the associated claim, including negation, dates and units? A real citation can still be irrelevant.
4. Correct refusal rate: among unsupported questions, how often does the system correctly abstain?
5. False refusal rate: among answerable questions, how often does it refuse? Reporting only correct refusals can reward a system that refuses everything.

An internal score derived from the same retrieved similarities is not independent ground truth. An LLM judge can speed review but can share the generator's biases; identify the judge and validate a sample with a human. Exact match or token overlap alone misses correct paraphrases and can reward copied wrong facts. The quote/numeric gate is a guardrail, not an NLI/entailment model.

The review template is `evaluation/reviews.example.json`. It is only a schema example, not a measured result. Supply one independently reviewed record per evaluated question:

```powershell
python -m scripts.evaluate --review-report artifacts/groq-test.json --reviews reviews.json --output artifacts/reviewed-test.json
```

The runner rejects missing/duplicate reviews and incomplete live runs; it does not manufacture answer correctness from retrieval scores. See the measured-results document for which reviews were actually completed and by whom.

## Failure diagnosis

| Observation | First investigation |
| --- | --- |
| Gold evidence absent from top k | Parsing, chunk boundaries, embedding truncation, query wording, k, missing documents |
| Gold evidence present but wrong answer | Prompt, context noise/order, model behavior, contradiction/date handling |
| Plausible answer with invalid citation | Citation ID mapping and evidence validation |
| Supported answers frequently refused | Over-strict evidence rules, prompt ambiguity, model formatting |
| Unanswerable questions confidently answered | Missing abstention cases, poor source selection, absent support checks |
| Only cold queries slow | Model initialization and first index build |
| Every query slow | Repeated model loading, multiple LLM calls, large context, unbounded analysis |
| 404/429/timeout | Provider availability/rate limits; these are errors, not correct refusals |

For the current corpus, archived and injected text can rank above the authoritative source. Treat that as a concrete ranking weakness even when Recall@5 is 1.0.

## Reliability and security checks

The automated suite exercises empty corpus, input bounds, valid PDF/TXT ingestion, corrupt and scanned/empty content, filename traversal, file limits, atomic upload failure, duplicate text across documents, restart, reset, concurrent writes, snapshot refresh, connection closure, authentication, unknown citations, fabricated quotes, unsupported numbers, provider failure and bounded agent tools. No test resets the user's running workspace. The evaluation corpus is temporary and isolated.

## Performance and cost

Keep first-load/index-build latency separate from warm retrieval. Measure p50 and p95 over queries, end-to-end answer latency, failure count and token totals. Provider token counts are usage, not a currency estimate; pricing varies by model and date. The default answer path makes one generation call; optional ablation can add up to three, and agent mode adds a routing call. These modes should not be mixed in latency/cost comparisons.

## Release decisions

Fix data loss, source identity, credential leaks and failing safety/reliability tests before release. Select product-specific quality thresholds on development data before the final test run. This initial authored test set is a baseline; no production acceptance threshold is inferred from it. Add a fresh regression case for each discovered failure, then keep an additional unseen question set for future assessment. Run live evaluations again after changing the model, prompt or retrieval configuration. CI runs deterministic tests and real retrieval without a paid provider key; it does not claim to rerun LLM generation quality on every commit.

Further reading: [Ragas faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/), [Ragas context recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/). This repository's evaluator is custom and is not a Ragas run.
