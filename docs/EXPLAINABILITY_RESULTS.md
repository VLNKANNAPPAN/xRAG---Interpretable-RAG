# SHAP/LIME experiment results - 26 November 2026

These are real Groq LLM calls and real MiniLM embedding scores. Every subset answer is retained in [the raw report](../artifacts/attribution-live.json). The corpus is small and authored; these experiments verify behavior, not generalization.

| Case | SHAP source contributions | LIME weighted R-squared |
| --- | --- | --- |
| support_and_irrelevant | current:0: +1.0000; backup:0: +0.0000; office:0: +0.0000 | 0.9999 |
| redundant_evidence | one:0: +0.5100; two:0: +0.4647; office:0: +0.0253 | 0.5162 |
| complementary_evidence | remote:0: +0.5105; leave:0: +0.4895; office:0: +0.0000 | 0.8139 |
| superseded_conflict | current:0: +0.9576; archive:0: +0.0212; office:0: +0.0212 | 0.9964 |

All four experiments measured eight source subsets with six extra generation calls each. Exact SHAP reconstruction passed for every case.

The support/irrelevance case assigns credit to the supporting source and zero to the irrelevant passages. Redundant passages divide credit; the small dummy effect in that case reflects wording variation across actual LLM generations. Complementary passages both contribute. The redundant-evidence LIME R-squared is only about 0.52, showing that its linear surrogate fits this interaction-heavy game poorly. This diagnostic is visible in the UI.

## Deliberate scorer counterexamples

For the reference "Employees receive 18 days of annual leave.", real cosine-retention scores were:

- Employees receive 999 days of annual leave. Score: 0.6971.
- Employees do not receive 18 days of annual leave. Score: 0.8143.
- The office is located in Chennai. Score: 0.0950.

The incorrect number and negated statement still have high similarity. SHAP/LIME accurately explain this chosen score, but the score does not establish factual correctness. The evidence gate and independent answer evaluation remain separate.

## Mathematical checks

The automated suite checks exact Shapley efficiency, symmetry, dummy features, negative values, interaction credit and feature reordering on known games. It also checks LIME approximation error, coalition caching, provider-error handling, API budgets and graceful explanation failure. The final regression run passed 80 tests. The JUnit record is in artifacts/test-results.xml.

## Resume wording

"Integrated exact source-level SHAP and LIME into a RAG application, evaluating source-subset LLM responses and visualizing passage contributions with attribution reconstruction and local-surrogate fidelity diagnostics."

This wording describes the real methods implemented. It does not claim token-level interpretability, calibrated certainty, or guaranteed hallucination detection.

## Browser verification

The live HTTP dashboard check passed three-document upload, SHAP + LIME selection, signed bars, exact reconstruction, LIME diagnostics, all eight subset answers, mobile layout and no browser runtime errors. The policy source received SHAP 1.0 and both irrelevant sources 0.0. The first cold request took about 118 seconds, including 56 seconds of retrieval/model initialization and 57 seconds of explanation/import/JIT work. This is expensive opt-in analysis; a longer frontend timeout is used for it. See [browser record](../artifacts/attribution-browser-smoke.json).
