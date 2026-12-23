# Genuine source-level SHAP and LIME

This document describes the historical 0.3 `/query` experiment. The active v1 UI
uses saved-answer asynchronous generator sensitivity and claim support attribution,
with fixed excluded context and persisted jobs. See the [current workflow](../README.md#optional-source-experiments),
[architecture](ARCHITECTURE.md) and [release evidence](RELEASE_REPORT.md). The older
UI selection instructions below apply only to that historical implementation.

## What is being explained?

The features are binary: is each retrieved passage present in the LLM context? Retrieval and the question stay fixed. Retained passages keep their original order. We explain the generator plus the application's evidence gate, conditional on those retrieved passages. We do not explain the retriever, hidden attention weights, individual tokens, or factual truth.

The scalar target is **validated-answer semantic retention**:

`v(S) = clip(cosine(embed(original validated answer), embed(validated answer generated with source subset S)), 0, 1)`

If a subset yields a refusal or fails evidence validation, its output score is zero. With no context the application refuses, so the baseline is zero without calling the provider. The original full-context answer is reused as the reference, so its score is one. Rejected/refused outputs are distinct outcomes in the coalition audit table. A provider error is never converted into a zero score: the explanation fails visibly while the already validated original answer remains available.

This is a defined, inspectable behavior score. It is not a hallucination detector or calibrated probability. Embedding similarity can miss numerical contradictions and negation; the live experiment explicitly measures examples of this limitation. A factually wrong answer can have high retention. Read the original and subset answers alongside their cited passages.

## Exact SHAP

The implementation uses the official `shap.ExactExplainer`. A zero-valued background masks all source-presence features. Every binary coalition is measured and cached once. The explainer consumes that complete score table. It computes each source's marginal effect averaged over all coalitions with Shapley weights, including interactions and redundant evidence.

For feature i, the value is the sum over all subsets S not containing i of:

`|S|! * (n-|S|-1)! / n! * (v(S union {i}) - v(S))`

We report the baseline, signed values, baseline plus the sum of values, and its difference from the full-context score. Values are not normalized into percentages or multiplied by retrieval similarity. An irrelevant feature in a genuinely unchanged game gets zero credit. Two jointly necessary symmetric sources divide their interaction credit; ordinary leave-one-out would assign the full loss to both and double-count it.

The values are exact for the **measured coalition table**, not exact expected attributions over the provider's stochastic output distribution. Temperature zero does not guarantee repeated responses are identical. The audit table preserves the realized outputs. A single-source explanation is mathematically valid but trivial: the sole source receives the full baseline-to-answer change; it does not demonstrate sophisticated attribution or factual reliability.

## LIME

The implementation uses the official `lime.lime_base.LimeBase.explain_instance_with_data`. The full-context binary mask is the first neighborhood point. We use the same complete coalition table, so selecting SHAP + LIME does not duplicate LLM requests.

Distance is square root of the normalized Hamming distance to the all-present mask. The kernel is `exp(-distance**2 / 0.75**2)`. A weighted Ridge surrogate with alpha 0.01 and an intercept fits the score locally, using all source features and seed 17. We report signed coefficients, intercept, weighted in-sample R-squared, predicted full-context score and residual. LIME coefficients are not Shapley values and need not sum to the actual output change. Nonlinear source interactions can produce a poor fit; low R-squared is disclosed, not hidden.

## Budget and API

Explanations are opt-in and limited to four retrieved passages. All returned passages are explained; none are silently truncated or excluded. The API rejects a larger requested k before calling the LLM. No explanation is produced for a refused answer or an extractive-only demo.

| Passages | Coalitions | Additional generation calls |
| --- | --- | --- |
| 1 | 2 | 0 |
| 2 | 4 | 2 |
| 3 | 8 | 6 |
| 4 | 16 | 14 |

Counts exclude the initial full-answer call and provider-internal retries. Empty/full outputs are reused as described above. Successful extra provider token usage is included in the response's usage totals. A 90-second cooperative explanation budget is checked between provider calls; an in-flight request can extend beyond it. The frontend displays the planned call count before submission. Start with three passages.

```json
{"query":"How many days of annual leave?","k":3,"explanation_method":"both"}
```

Allowed methods: `none` (default), `shap`, `lime`, `both`. Use `/query`; agent mode and legacy `explain_sources` ablation cannot be combined with SHAP/LIME in the same request. The original ablation remains available separately. `backend/explainability/shap_attribution.py` is now a compatibility wrapper around genuine exact SHAP rather than the former leave-one-out heuristic.

## Dashboard

Choose "Exact SHAP", "LIME", or "SHAP + LIME" under "Explain source contributions". Choose one to four retrieved passages. The response shows signed contribution bars tied to source ID, filename, page and passage; SHAP reconstruction error; LIME fit/residual; measured subsets and their generated answers; and the score definition and limitations. Provider failures leave the original answer visible with an explanation-error message.

## Testing and reproduction

`python -m pytest -q tests/test_attribution.py` tests exact additive effects, symmetry and interaction credit, dummy sources, negative effects, feature-order invariance, repeatability on a fixed table, low LIME fit on a nonlinear game, source metadata, coalition caching, time/call budgets, invalid scores, provider errors, API bounds and graceful explanation failure. The remaining application tests verify the RAG itself.

For real provider experiments with real MiniLM embeddings:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_attribution
```

This creates an isolated fictional corpus and runs support-versus-irrelevance, redundant-source, complementary-source and superseded-conflict cases. Results and every raw coalition answer are saved in `artifacts/attribution-live.json`. Mathematical reconstruction does not validate factual correctness; inspect the semantic-similarity counterexamples and actual source/answer pairs. These few authored experiments are behavioral checks, not broad generalization evidence.

## Interview explanation

"I treat retrieved passages as binary features and explain a defined output score: how much the validated answer is retained when different source subsets are supplied. With up to four passages I can enumerate all subsets, cache their actual LLM responses, and use Exact SHAP to divide source contributions including interactions. I also fit a LIME surrogate and report its R-squared and residual. I verify Shapley properties on known games, then run real supporting, irrelevant, redundant and conflicting-source experiments. The explanations measure source sensitivity, while correctness and faithfulness are evaluated separately."

## References

- [SHAP ExactExplainer](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html)
- [LIME LimeBase and weighted local explanation](https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_base.LimeBase)
