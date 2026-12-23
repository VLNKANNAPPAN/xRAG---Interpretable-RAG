import pytest
from fastapi.testclient import TestClient

from backend.contracts import Draft, Verification, VerifiedQueryRequest
from backend.main import create_app
from backend.verified_service import VerifiedService
from tests.test_ingestion_versions import document


class FixtureVerifier:
    identity, version = "fixture-verifier", "1"

    def __init__(self, status="supported"):
        self.status, self.calls = status, 0

    def verify(self, claim, sources, alternatives=(), filters=None):
        self.calls += 1
        return Verification(
            status=self.status,
            reason="Explicit fixture verdict; no semantic model was run",
            relevant_spans=claim.evidence,
            verifier_id=self.identity,
            verifier_version=self.version,
        ), {"total_tokens": 7}


def generator_for(
    text=None, quote=None, *, facets=("leave",), kind="direct", calculation=None
):
    def generate(question, sources, requested=()):
        return Draft.model_validate(
            {
                "requested_facets": requested or facets,
                "claims": [
                    {
                        "text": text or sources[0]["text"],
                        "facet": (requested or facets)[0],
                        "type": kind,
                        "evidence": [
                            {
                                "source_id": sources[0]["id"],
                                "quote": quote or sources[0]["text"],
                            }
                        ],
                        "calculation": calculation,
                    }
                ],
            }
        ), {"total_tokens": 12}

    return generate


@pytest.fixture
def versioned(store):
    store.add_documents([document(store, "Employees receive 18 days of annual leave.")])
    return store


def test_verified_answer_is_saved_with_exact_snapshot_and_metering(versioned):
    verifier = FixtureVerifier()
    service = VerifiedService(versioned, generator_for(), verifier)
    detail = service.query(VerifiedQueryRequest(query="Annual leave?"))
    assert detail.answer.status == "answered"
    assert (
        detail.answer.published_text == "Employees receive 18 days of annual leave. [1]"
    )
    assert detail.answer.usage["total_tokens"] == 19 and verifier.calls == 1
    claim = detail.answer.published_claims[0]
    assert claim.verification.deterministic_checks["span_alignment"] is True
    assert claim.claim.evidence[0].quote == detail.snapshot.sources[0].text
    assert versioned.answer(detail.answer.answer_id) == detail.model_dump(mode="json")
    versioned.add_documents([document(versioned, "Another document.", "new.txt")])
    assert versioned.answer(detail.answer.answer_id) == detail.model_dump(mode="json")


@pytest.mark.parametrize(
    "text,quote,status",
    [
        ("Employees do not receive 18 days of annual leave.", None, "contradicted"),
        ("Employees receive 18 hours of annual leave.", None, "contradicted"),
        ("Employees receive 19 days of annual leave.", None, "insufficient_evidence"),
        (
            "Employees receive 18 days of annual leave.",
            "Fabricated quotation.",
            "insufficient_evidence",
        ),
    ],
)
def test_false_quotes_negation_units_and_quantities_are_withheld(
    versioned, text, quote, status
):
    verifier = FixtureVerifier()
    detail = VerifiedService(versioned, generator_for(text, quote), verifier).query(
        VerifiedQueryRequest(query="Leave?")
    )
    assert detail.answer.status == "abstained" and detail.answer.published_text is None
    assert detail.answer.withheld_claims[0].verification.status == status
    assert verifier.calls == 0


@pytest.mark.parametrize(
    "source,claim",
    [
        ("Alice reports to Bob.", "Bob reports to Alice."),
        ("Alpha is greater than Beta.", "Alpha is less than Beta."),
        ("The effective year is 2025.", "The effective year is 2026."),
    ],
)
def test_entity_date_and_comparison_regressions(store, source, claim):
    store.add_documents([document(store, source)])
    verifier = FixtureVerifier()
    result = VerifiedService(store, generator_for(claim), verifier).query(
        VerifiedQueryRequest(query="Policy?")
    )
    assert result.answer.status == "abstained" and verifier.calls == 0


def test_quote_existence_does_not_override_semantic_contradiction(versioned):
    verifier = FixtureVerifier("contradicted")
    detail = VerifiedService(versioned, generator_for(), verifier).query(
        VerifiedQueryRequest(query="Leave?")
    )
    assert detail.answer.status == "abstained" and verifier.calls == 1


def test_partial_answer_lists_unmet_facets(versioned):
    detail = VerifiedService(
        versioned, generator_for(facets=("leave", "salary")), FixtureVerifier()
    ).query(VerifiedQueryRequest(query="Leave and salary?"))
    assert detail.answer.status == "partial" and detail.answer.unmet_facets == (
        "salary",
    )
    assert detail.answer.published_claims


def test_verifier_timeout_is_failed_not_abstained_and_retains_answer_record(versioned):
    class TimeoutVerifier(FixtureVerifier):
        def verify(self, *args):
            raise TimeoutError("private provider details")

    client = TestClient(
        create_app(
            versioned, draft_generator=generator_for(), verifier=TimeoutVerifier()
        )
    )
    response = client.post("/v1/query", json={"query": "Leave?"})
    assert response.status_code == 503
    data = response.json()
    assert data["answer"]["status"] == "failed"
    assert (
        data["answer"]["withheld_claims"][0]["verification"]["status"]
        == "verification_unavailable"
    )
    assert "private provider details" not in response.text
    assert client.get(f"/answers/{data['answer']['answer_id']}").json() == data


def test_generation_failure_is_explicit_and_no_draft_is_published(versioned):
    def fail(*args):
        raise RuntimeError("secret-provider-message")

    detail = VerifiedService(versioned, fail, FixtureVerifier()).query(
        VerifiedQueryRequest(query="Leave?")
    )
    assert detail.answer.status == "failed" and not detail.answer.published_claims
    assert "secret-provider-message" not in detail.model_dump_json()


def test_extractive_configuration_cannot_send_a_v1_provider_request(
    versioned, monkeypatch
):
    monkeypatch.setattr("backend.main.GENERATION_MODE", "extractive")

    def never(*args):
        pytest.fail("Extractive configuration must not invoke generation")

    response = TestClient(create_app(versioned, draft_generator=never)).post(
        "/v1/query", json={"query": "Leave?"}
    )
    assert response.status_code == 503 and "disabled" in response.json()["detail"]


def test_upload_metadata_errors_are_actionable_and_precede_model_loading(
    store, monkeypatch
):
    def never():
        pytest.fail("Invalid metadata must be rejected before loading the tokenizer")

    monkeypatch.setattr("backend.store.tokenizer_config", never)
    response = TestClient(create_app(store)).post(
        "/upload",
        files={"files": ("policy.txt", b"A valid policy.", "text/plain")},
        data={"metadata_json": '{"policy.txt":{"effective_from":"2025-01-01"}}'},
    )
    assert response.status_code == 422 and "provenance" in response.json()["detail"]
    assert store.documents() == []


@pytest.mark.parametrize(
    "text,claim",
    [
        ("The meal cap is INR600.", "The meal cap is 600 INR."),
        ("The meal cap is USD 600.", "The meal cap is 600 USD."),
        ("The cap is 600INR.", "The cap is INR600."),
        (
            "The record ID is 123456789012345678901234567890.",
            "The record ID is 123456789012345678901234567890.",
        ),
    ],
)
def test_literal_currency_and_large_identifiers_do_not_fail_numeric_checks(
    store, text, claim
):
    store.add_documents([document(store, text)])
    result = VerifiedService(store, generator_for(claim), FixtureVerifier()).query(
        VerifiedQueryRequest(query="Policy?")
    )
    assert result.answer.status == "answered"


def test_joint_evidence_and_arithmetic_are_recomputed(store):
    store.add_documents(
        [document(store, "Team Alpha has 12 days. Team Beta has 8 days.")]
    )

    def draft(question, sources, requested=()):
        return {
            "requested_facets": ["total"],
            "claims": [
                {
                    "text": "The teams have 20 days in total.",
                    "facet": "total",
                    "type": "derived",
                    "evidence": [
                        {
                            "source_id": sources[0]["id"],
                            "quote": "Team Alpha has 12 days.",
                        },
                        {
                            "source_id": sources[0]["id"],
                            "quote": "Team Beta has 8 days.",
                        },
                    ],
                    "calculation": {
                        "operation": "sum",
                        "operands": [
                            {"value": "12", "unit": "days", "evidence_index": 0},
                            {"value": "8", "unit": "days", "evidence_index": 1},
                        ],
                        "result": "20",
                        "unit": "days",
                    },
                }
            ],
        }, {}

    result = VerifiedService(store, draft, FixtureVerifier()).query(
        VerifiedQueryRequest(query="Total days?")
    )
    assert result.answer.status == "answered"
    assert len(result.answer.published_claims[0].claim.evidence) == 2

    def wrong(*args):
        data, usage = draft(*args)
        data["claims"][0]["calculation"]["result"] = "21"
        data["claims"][0]["text"] = "The teams have 21 days in total."
        return data, usage

    result = VerifiedService(store, wrong, FixtureVerifier()).query(
        VerifiedQueryRequest(query="Total days?")
    )
    assert (
        result.answer.status == "abstained"
        and "recomputation" in result.answer.withheld_claims[0].verification.reason
    )


def test_deleting_one_version_removes_only_dependent_saved_answers(versioned):
    detail = VerifiedService(versioned, generator_for(), FixtureVerifier()).query(
        VerifiedQueryRequest(query="Leave?")
    )
    other = document(versioned, "Support is open weekdays.", "support.txt")
    versioned.add_documents([other])
    unrelated = VerifiedService(versioned, generator_for(), FixtureVerifier()).query(
        VerifiedQueryRequest(query="Support?", filters={"version_id": other["id"]})
    )
    assert versioned.delete_document(detail.snapshot.sources[0].doc_id)
    assert versioned.answer(detail.answer.answer_id) is None
    assert versioned.answer(unrelated.answer.answer_id) is not None


@pytest.mark.parametrize(
    "path,method,payload",
    [
        ("/v1/query", "post", {"query": "Leave?"}),
        ("/answers/unknown", "get", None),
        ("/answers/unknown/explanations", "post", {"groups": [["source"]]}),
        ("/explanations/unknown", "get", None),
        ("/documents/unknown/pages/1", "get", None),
        ("/documents/unknown", "delete", None),
        ("/warmup", "post", None),
    ],
)
def test_new_endpoints_require_workspace_auth(
    store, monkeypatch, path, method, payload
):
    monkeypatch.setenv("XRAG_API_KEY", "test-key")
    client = TestClient(create_app(store))
    args = {"json": payload} if payload is not None else {}
    assert getattr(client, method)(path, **args).status_code == 401
