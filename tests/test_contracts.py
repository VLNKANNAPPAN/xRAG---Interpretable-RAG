import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.contracts import (
    AnswerV1,
    DocumentVersion,
    EvidenceSpan,
    Passage,
    QueryResponse,
)
from backend.main import create_app
from backend.service import RagService
from scripts.export_contracts import examples, exports

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("status", ["answered", "partial", "abstained", "failed"])
def test_example_round_trips_preserve_diagnostics(status):
    answer = AnswerV1.model_validate(examples()["answers"][status])
    assert AnswerV1.model_validate_json(answer.model_dump_json()) == answer


@pytest.mark.parametrize(
    "status", ["contradicted", "insufficient_evidence", "verification_unavailable"]
)
def test_unverified_claim_cannot_enter_published_contract(status):
    data = copy.deepcopy(examples()["answers"]["answered"])
    data["published_claims"][0]["verification"]["status"] = status
    with pytest.raises(ValidationError, match="Only supported"):
        AnswerV1.model_validate(data)


def test_partial_answer_requires_visible_unmet_facets():
    data = examples()["answers"]["partial"]
    data["unmet_facets"] = []
    with pytest.raises(ValidationError, match="unmet facets"):
        AnswerV1.model_validate(data)


def test_failed_response_cannot_be_relabelled_abstention():
    data = examples()["answers"]["failed"]
    data["status"] = "abstained"
    with pytest.raises(ValidationError, match="Failure reasons"):
        AnswerV1.model_validate(data)


def test_span_alignment_is_exact_and_source_specific():
    passage = Passage.model_validate(examples()["passage"])
    data = examples()["answers"]["answered"]["published_claims"][0]["claim"][
        "evidence"
    ][0]
    assert EvidenceSpan.model_validate(data).validate_against(passage)
    for change in (
        {"quote": data["quote"].upper()},
        {"passage_id": "identical-other-source"},
    ):
        with pytest.raises(ValueError, match="align"):
            EvidenceSpan.model_validate({**data, **change}).validate_against(passage)


def test_invalid_offsets_and_extra_fields_are_rejected():
    data = examples()["answers"]["answered"]["published_claims"][0]["claim"][
        "evidence"
    ][0]
    with pytest.raises(ValidationError, match="offsets"):
        EvidenceSpan.model_validate({**data, "start": 1})
    with pytest.raises(ValidationError, match="Extra inputs"):
        EvidenceSpan.model_validate({**data, "confidence": 0.99})


def test_unknown_authority_stays_unknown_and_dates_need_provenance():
    data = examples()["document_version"]
    assert DocumentVersion.model_validate(data).authority is None
    with pytest.raises(ValidationError, match="Authority requires"):
        DocumentVersion.model_validate({**data, "authority": "official"})
    with pytest.raises(ValidationError, match="Effective dates require"):
        DocumentVersion.model_validate({**data, "effective_from": "2026-01-01"})


def test_checked_in_contracts_have_not_drifted():
    for name, expected in exports().items():
        assert json.loads((ROOT / name).read_text(encoding="utf-8")) == expected


def test_live_baseline_contract_is_additive_and_documented(populated):
    def generator(question, sources):
        return [
            {
                "text": sources[0]["text"],
                "source_id": sources[0]["id"],
                "quote": sources[0]["text"],
            }
        ], {}

    client = TestClient(create_app(populated, generator))
    data = client.post("/query", json={"query": "Annual leave?"}).json()
    assert not data["refused"] and data["answer"]
    assert data["api_version"] == "0.3"
    assert data["evidence_validation"] == "legacy_quote_and_number_checks"
    assert QueryResponse.model_validate(data).model_dump(exclude_unset=True) == data
    assert "explanation" not in data
    operation = client.get("/openapi.json").json()["paths"]["/query"]["post"]
    assert operation["responses"]["200"]["content"]["application/json"]["schema"][
        "$ref"
    ].endswith("/QueryResponse")


def test_baseline_negation_counterexample_is_not_called_semantic_support(populated):
    # A known baseline defect, retained so later verifier comparisons cannot hide it.
    def generator(question, sources):
        return [
            {
                "text": "Employees do not receive 18 days of annual leave.",
                "source_id": sources[0]["id"],
                "quote": sources[0]["text"],
            }
        ], {}

    data = RagService(populated, generator).query("Annual leave?")
    assert not data["refused"]
    assert data["evidence_validation"] == "legacy_quote_and_number_checks"
    assert "supported" not in data
