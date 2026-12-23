# Evidence contracts

`backend/contracts.py` is the source of truth. Regenerate with `python -m scripts.export_contracts`; `--check` detects export drift.

## Active v1

`POST /v1/query` and `GET /answers/{id}` return `AnswerDetail`: an `AnswerV1` and immutable `EvidenceSnapshot`. SQLite stores the complete records.

- A document has a logical family ID, physical version ID, digest, import/extraction identity and optional traceable applicability/authority metadata. Unknown authority/dates remain null.
- Passage offsets are end-exclusive Python character indices into retained page text; evidence offsets are into the identified passage. Exact text, IDs and digests are checked.
- Claims retain multiple evidence spans, requested facets and optional declared arithmetic. A schema alone does not establish support.
- Verdicts are supported, contradicted, insufficient evidence or verification unavailable, with reasons, verifier identity/version and raw diagnostics.
- Only supported claims enter published text. Publication joins exactly those claim texts and citation markers, adding no factual prose. Partial answers expose unmet facets. Failed infrastructure remains separate from abstention.
- Snapshots record generation and verifier contexts/settings, filters, corpus revision and embedding identity. Answer-detail validation rejects unknown passage IDs and invalid spans.
- `ExplanationRequest` names generator sensitivity or claim support attribution, with one to four nonempty disjoint passage groups. The latter requires a claim ID.

Provider schemas restrict source IDs to the supplied context and require null model offsets. The server resolves a unique exact quote; a malformed response is unavailable verification, not evidence of contradiction. Existing legacy records without retained extraction text need reupload for exact verification.

## Deprecated baseline 0.3

`POST /query` retains `QueryResponse` for regression compatibility and historical SHAP/LIME experiments. `evidence_validation: "legacy_quote_and_number_checks"` describes normalized quote/number checks, not semantic support. Its known negation defect remains a permanent baseline test. The UI uses v1. The agent route returns 410.

`examples.json` contains synthetic fixture-labelled answered, partial, abstained and failed illustrations. They are contract examples, not measured quality results.
