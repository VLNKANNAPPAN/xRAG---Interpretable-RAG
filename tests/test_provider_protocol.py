from types import SimpleNamespace

import pytest

from backend.contracts import Draft, DraftClaim
from backend.generation.generator import ProviderError
from backend.provider import strict_schema, structured_call
from backend.verification.semantic import LLMVerifier, SemanticVerdict
from backend.verification.spans import resolve_claim
from backend.verified_service import assess
from scripts.evaluate_verified import BudgetVerifier, CallBudget
from tests.test_ingestion_versions import document


def test_draft_omits_empty_caller_facets_and_preserves_explicit_facets(monkeypatch):
    from backend.generation.draft import generate_draft

    payloads = []

    def capture(system, payload, *args, **kwargs):
        payloads.append(payload)

    monkeypatch.setattr("backend.generation.draft.structured_call", capture)
    generate_draft("What is the salary?", [])
    assert "requested_facets" not in payloads[-1]
    generate_draft("Leave and salary?", [], ("leave", "salary"))
    assert payloads[-1]["requested_facets"] == ["leave", "salary"]


def test_provider_schema_limits_source_ids_and_uses_server_offsets():
    schema = strict_schema(Draft, ("known:0", "known:1"))
    evidence = schema["$defs"]["EvidenceCandidate"]
    assert evidence["properties"]["source_id"]["enum"] == ["known:0", "known:1"]
    assert evidence["properties"]["start"] == {"type": "null"}
    assert evidence["properties"]["end"] == {"type": "null"}
    assert set(evidence["required"]) == set(evidence["properties"])
    assert evidence["additionalProperties"] is False


def client_factory(response=None, error=None, options=None):
    class Client:
        def __init__(self, **kwargs):
            if options is not None:
                options.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def create(self, **kwargs):
            if error:
                raise error
            return response

    return Client


def response(content, finish="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=content)
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
    )


def test_invalid_or_truncated_provider_output_keeps_known_usage(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    for result in (response("{}"), response("{}", "length")):
        monkeypatch.setattr("backend.provider.OpenAI", client_factory(result))
        with pytest.raises(ProviderError) as error:
            structured_call("system", {}, Draft, "fixture")
        assert error.value.usage["total_tokens"] == 12
        assert "fixture-key" not in str(error.value)


def test_quota_error_has_no_retries_and_blocks_further_budget_calls(monkeypatch):
    class QuotaError(RuntimeError):
        status_code = 429

    options = {}
    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    monkeypatch.setattr(
        "backend.provider.OpenAI",
        client_factory(error=QuotaError("private-error"), options=options),
    )
    with pytest.raises(ProviderError) as error:
        structured_call("system", {}, Draft, "fixture")
    assert error.value.kind == "rate_limit" and options["max_retries"] == 0
    assert error.value.usage["usage_unavailable_calls"] == 1
    backend = LLMVerifier()
    calls = []

    def fail(*args):
        calls.append(1)
        raise error.value

    monkeypatch.setattr(backend, "verify", fail)
    budget = CallBudget(10)
    verifier = BudgetVerifier(backend, budget)
    for _ in range(2):
        with pytest.raises(ProviderError):
            verifier.verify(None, [])
    assert calls == [1] and budget.blocked_reason == "rate_limit"


def test_invalid_verifier_quote_is_unavailable_and_fully_metered(store, monkeypatch):
    store.add_documents([document(store, "Annual leave is 18 days.")])
    sources = store.search("leave")
    candidate = DraftClaim(
        text="Annual leave is 18 days.",
        facet="leave",
        evidence=[{"source_id": sources[0]["id"], "quote": sources[0]["text"]}],
    )
    verdict = SemanticVerdict(
        status="contradicted",
        reason="Fixture",
        addresses_requested_facet=True,
        conflicts=[
            {"source_id": sources[0]["id"], "quote": "Fabricated conflict quote"}
        ],
    )
    monkeypatch.setattr(
        "backend.verification.semantic.structured_call",
        lambda *args, **kwargs: (verdict, {"total_tokens": 13, "provider_calls": 1}),
    )
    assessed, usage = assess(
        candidate, "c1", sources, [], LLMVerifier(), {"_question": "Leave?"}
    )
    assert assessed.verification.status == "verification_unavailable"
    assert (
        assessed.verification.diagnostics["error_kind"] == "invalid_verifier_evidence"
    )
    assert usage["total_tokens"] == 13 and usage["provider_calls"] == 1
    assert assessed.verification.diagnostics["raw_verdict"]["conflicts"]


def test_irrelevant_true_claim_does_not_answer_a_question_facet(store, monkeypatch):
    store.add_documents([document(store, "Annual leave is 18 days.")])
    sources = store.search("leave")
    candidate = DraftClaim(
        text="Annual leave is 18 days.",
        facet="salary",
        evidence=[{"source_id": sources[0]["id"], "quote": sources[0]["text"]}],
    )
    claim, errors = resolve_claim(candidate, "c1", sources)
    assert not errors
    verdict = SemanticVerdict(
        status="supported",
        reason="The quote is true but irrelevant to salary",
        addresses_requested_facet=False,
        conflicts=[],
    )
    monkeypatch.setattr(
        "backend.verification.semantic.structured_call",
        lambda *args, **kwargs: (verdict, {}),
    )
    result, _ = LLMVerifier().verify(
        claim, sources, [], {"_question": "What is the salary?"}
    )
    assert (
        result.status == "insufficient_evidence"
        and result.diagnostics["addresses_requested_facet"] is False
    )
