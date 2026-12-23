# Evidence contracts

`backend/contracts.py` is the source of truth. Regenerate the JSON artifacts with
`python -m scripts.export_contracts`; CI checks them with `--check`.

## Current API (0.3)

`POST /query` uses the typed `QueryResponse` model in OpenAPI. Existing answer,
refusal, citation, retrieval, usage and explanation fields remain compatible.
Two additive fields identify the response version (`api_version: "0.3"`) and the
checks actually performed (`evidence_validation: "legacy_quote_and_number_checks"`
or `"not_performed"`). Optional explanation fields remain absent unless supplied.
Provider errors remain HTTP 503, separate from evidence-based refusal.

The legacy gate normalizes whitespace/case and compares sets of numeric strings.
It does not verify exact character offsets, negation, entity relationships, units,
dates, arithmetic, applicability or semantic support. The negation counterexample
in `tests/test_contracts.py` records this known baseline defect. Passing this gate
does not receive a `supported` verdict.

## Target verified-answer contract (1.0)

`DocumentVersion`, `Passage`, `EvidenceSpan`, `Claim`, `Verification` and `AnswerV1`
define the next slice. They are **not yet emitted by a live endpoint or stored in
SQLite**. No conversion invents versions, offsets, snapshots, metadata authority
or verifier results for existing data. Database migration and API activation are
later work packages.

- Passage offsets are Python character indices into retained extracted page text;
  evidence offsets are character indices into the identified passage. All end
  offsets are exclusive. `EvidenceSpan.validate_against` checks ID and exact text.
- Quote alignment is a distinct check from semantic support. A schema can validate
  the shape of a verdict; only the future verifier can establish its justification.
- Unknown authority/effective dates remain null; supplied values require provenance.
- Only `supported` claims may appear in `published_claims`. Partial answers require
  visible unmet facets. Failed checks retain `verification_unavailable` diagnostics;
  infrastructure failures have `status: "failed"` and an explicit failure reason.
- Records prohibit extra fields and non-finite scores. They retain raw diagnostic
  scores without combining them into a correctness percentage.

`examples.json` contains synthetic, fixture-labelled examples of answered, partial,
abstained and failed records. They are contract illustrations, not quality results.
Derived-operand execution, conflict search, snapshot persistence and influence-job
records will be added with their implementations; the current schemas do not
establish those capabilities.
