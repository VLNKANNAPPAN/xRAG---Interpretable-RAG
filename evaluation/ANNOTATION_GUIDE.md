# Evidence annotation protocol (initial version)

The current corpus is authored fictional policy/technical text. `manifest.json`
freezes the current files and records the original split membership. The 28 `test`
questions are historical regression evidence: earlier test failures informed fixes.
They are not a locked holdout. Keep them and their reports unchanged when adding
the new suite. Independent human adjudication is still unfinished.

For each new case, record a stable case ID, question, document family and version,
requested date/scope, primary category, secondary tags and requested answer facets.
Group shared templates, paraphrases and document families before splitting. Keep
all related versions in one split unless a documented evaluation specifically
requires a different arrangement. Multi-family cases connect those groups.

Annotate evidence against retained extraction text, not a generated answer:

1. Mark each answerable facet and every jointly required passage. Record stable
   passage/version IDs, exact quotes and end-exclusive character offsets.
2. Write the smallest useful atomic reference claims. Preserve names, quantities,
   units, dates, negation, conditions and applicability. For arithmetic, record the
   operands, units, operation and evidence for each operand.
3. Label each claim/evidence pair as supported, contradicted or insufficient
   evidence, with a reason. A quote occurring in a document is not enough for a
   supported label. Record unresolved applicable-source conflicts separately.
4. For unanswerable questions, mark unmet facets and why the bounded corpus lacks
   the required evidence. An old/current version conflict may require clarification
   rather than selecting the passage with the highest retrieval score.
5. Record annotator identity/type and adjudication status. Label model-generated
   drafts and self-annotation. Use an independent human review when available.

`verification_unavailable` is an execution outcome, not a human semantic label.
Keep timeouts, provider failures and all attempted cases visible in evaluation
reports. Report completion, useful answer coverage and published-claim support
precision together; do not remove failures from the denominator silently.

The 60-case development slice is now authored in `development_suite.json` by
`scripts/build_development_suite.py`: 12 families and 26 synthetic documents,
with exact evidence quotes and self-authored claim labels. Independent review
remains pending. It is development data used during implementation, not validation.
The proposed 180-case development/validation/holdout suite in
[the plan](../docs/plans/xRAG_Action_Plan.md) remains unfinished.
`locked_holdout_case_ids` is empty until a genuinely new grouped holdout
is frozen. Thresholds must be recorded before that holdout is run, and holdout
results must never guide prompt or threshold tuning.
