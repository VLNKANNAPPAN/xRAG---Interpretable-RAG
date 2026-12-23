from itertools import product

import pytest
from fastapi.testclient import TestClient

from backend.explainability.coalitions import (
    AttributionError,
    explain_game,
    explain_sources,
)
from backend.generation.generator import ProviderError
from backend.main import create_app


def game(n, function):
    return {mask: function(mask) for mask in product((0, 1), repeat=n)}


def test_exact_shap_recovers_known_additive_effects():
    result = explain_game(
        game(2, lambda m: 0.1 + 0.2 * m[0] + 0.5 * m[1]), ["a", "b"], "shap"
    )
    assert result["shap"]["values"] == pytest.approx([0.2, 0.5])
    assert result["shap"]["base_value"] == pytest.approx(0.1)
    assert result["shap"]["additivity_error"] < 1e-10


def test_exact_shap_splits_interaction_unlike_leave_one_out():
    result = explain_game(game(2, lambda m: float(all(m))), ["a", "b"], "shap")
    assert result["shap"]["values"] == pytest.approx([0.5, 0.5])
    # Leave-one-out would assign 1 to each and double-count this interaction.
    assert result["shap"]["reconstruction"] == 1


def test_exact_shap_dummy_source_is_zero():
    result = explain_game(
        game(3, lambda m: 0.6 * m[0] + 0.4 * m[1]), ["a", "b", "dummy"], "both"
    )
    assert result["shap"]["values"] == pytest.approx([0.6, 0.4, 0])
    assert abs(result["lime"]["values"][2]) < 0.02
    assert result["lime"]["weighted_r_squared"] > 0.99


def test_negative_contributions_are_preserved():
    result = explain_game(
        game(2, lambda m: 0.2 + 0.7 * m[0] - 0.1 * m[1]),
        ["support", "distractor"],
        "both",
    )
    assert result["shap"]["values"] == pytest.approx([0.7, -0.1])
    assert result["lime"]["values"][1] < 0


def test_lime_discloses_poor_fit_to_nonlinear_game():
    result = explain_game(game(3, lambda m: float(sum(m) % 2)), ["a", "b", "c"], "lime")
    assert result["lime"]["weighted_r_squared"] < 0.5
    assert "shap" not in result


def test_explanation_invariant_to_feature_reordering():
    first = explain_game(game(2, lambda m: 0.7 * m[0] + 0.3 * m[1]), ["a", "b"], "shap")
    second = explain_game(
        game(2, lambda m: 0.3 * m[0] + 0.7 * m[1]), ["b", "a"], "shap"
    )
    assert first["shap"]["values"] == pytest.approx(second["shap"]["values"][::-1])


def test_explainers_reproducible_for_cached_game():
    scores = game(3, lambda m: float(any(m)))
    assert explain_game(scores, ["a", "b", "c"], "both") == explain_game(
        scores, ["a", "b", "c"], "both"
    )


@pytest.mark.parametrize(
    "scores,names",
    [
        ({(0,): 0}, ["a"]),
        ({(0,): 0, (1,): float("nan")}, ["a"]),
        ({}, []),
        ({}, ["a"] * 2),
        ({}, list("abcde")),
    ],
)
def test_incomplete_or_invalid_games_rejected(scores, names):
    with pytest.raises(ValueError):
        explain_game(scores, names)


def sources():
    return [
        {
            "id": "policy:0",
            "source": "policy.txt",
            "text": "Annual leave is 18 days.",
            "metadata": {"page": 2},
            "similarity": 0.8,
        },
        {
            "id": "office:0",
            "source": "office.txt",
            "text": "The office is in Chennai.",
            "metadata": {"page": 1},
            "similarity": 0.6,
        },
    ]


def generator(question, subset):
    support = next((s for s in subset if s["id"] == "policy:0"), None)
    claims = (
        [
            {
                "text": "Annual leave is 18 days.",
                "source_id": support["id"],
                "quote": support["text"],
            }
        ]
        if support
        else []
    )
    return claims, {"total_tokens": 7}


def response(context=None):
    context = context or sources()
    return {
        "answer": "Annual leave is 18 days. [1]",
        "refused": False,
        "generation_mode": "groq",
        "top_chunks": context,
        "citations": [{"text": "Annual leave is 18 days."}],
    }


def exact_scorer(reference, answers):
    return [float(answer == reference) for answer in answers]


def test_live_pipeline_wrapper_measures_real_subsets_and_dummy_source():
    calls = []

    def recording(q, s):
        calls.append([r["id"] for r in s])
        return generator(q, s)

    result = explain_sources(
        "Annual leave?", response(), recording, "both", exact_scorer
    )
    assert len(calls) == 2 and result["additional_generation_calls"] == 2
    assert result["coalition_count"] == 4 and result["usage"]["total_tokens"] == 14
    assert result["shap"]["values"] == pytest.approx([1, 0])
    assert all(len(call) == 1 for call in calls)
    assert result["sources"][0]["page"] == 2
    assert (
        next(r for r in result["coalitions"] if r["mask"] == [0, 0])["outcome"]
        == "empty_context_refusal"
    )


def test_single_source_needs_no_extra_generation():
    def never(*_):
        raise AssertionError("No coalition calls for a single source")

    result = explain_sources(
        "leave", response(sources()[:1]), never, "both", exact_scorer
    )
    assert result["additional_generation_calls"] == 0
    assert result["shap"]["values"] == [1]


def test_provider_failure_never_becomes_a_zero_score():
    def fail(*_):
        raise ProviderError("provider unavailable")

    with pytest.raises(AttributionError, match="no partial attribution"):
        explain_sources("leave", response(), fail, "both", exact_scorer)


def test_malformed_coalition_evidence_is_rejected():
    def invalid(q, s):
        return [
            {"text": "18 days", "source_id": "fabricated", "quote": "fabricated"}
        ], {}

    result = explain_sources("leave", response(), invalid, "shap", exact_scorer)
    assert all(
        r["outcome"] == "evidence_gate_rejected"
        for r in result["coalitions"]
        if sum(r["mask"]) == 1
    )
    assert result["shap"]["values"] == pytest.approx([0.5, 0.5])


def test_time_budget_does_not_publish_partial_scores():
    with pytest.raises(AttributionError, match="time budget"):
        explain_sources(
            "leave", response(), generator, "both", exact_scorer, deadline_seconds=-1
        )


@pytest.mark.parametrize("value", [float("nan"), -1, 1.2])
def test_invalid_similarity_score_rejected(value):
    with pytest.raises(AttributionError, match="invalid scores"):
        explain_sources("leave", response(), generator, "shap", lambda *_: [value])


def test_api_explanation_budget_checked_before_generation(store):
    client = TestClient(create_app(store))
    assert (
        client.post(
            "/query", json={"query": "leave", "k": 5, "explanation_method": "both"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/query", json={"query": "leave", "k": 3, "explanation_method": "unknown"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/query",
            json={
                "query": "leave",
                "k": 3,
                "explain_sources": True,
                "explanation_method": "shap",
            },
        ).status_code
        == 422
    )


def test_api_returns_genuine_explanation_and_usage(populated):
    def answer(q, s):
        return [
            {"text": s[0]["text"], "quote": s[0]["text"], "source_id": s[0]["id"]}
        ], {"total_tokens": 8}

    data = (
        TestClient(create_app(populated, answer))
        .post("/query", json={"query": "leave", "k": 3, "explanation_method": "both"})
        .json()
    )
    assert data["explanation"]["shap"]["implementation"] == "shap.ExactExplainer"
    assert data["explanation"]["lime"]["implementation"] == "lime.lime_base.LimeBase"
    assert data["usage"]["total_tokens"] == 8


def test_failed_explanation_preserves_valid_answer(populated, monkeypatch):
    def answer(q, s):
        return [
            {"text": s[0]["text"], "quote": s[0]["text"], "source_id": s[0]["id"]}
        ], {"total_tokens": 8}

    def fail(*_):
        raise AttributionError("Explanation unavailable", {"total_tokens": 5}, 1)

    monkeypatch.setattr("backend.explainability.coalitions.explain_sources", fail)
    data = (
        TestClient(create_app(populated, answer))
        .post("/query", json={"query": "leave", "k": 3, "explanation_method": "shap"})
        .json()
    )
    assert not data["refused"] and data["answer"]
    assert (
        "explanation" not in data
        and data["explanation_error"] == "Explanation unavailable"
    )
    assert data["usage"]["total_tokens"] == 13


def test_retired_agent_cannot_silently_ignore_explanation_request(store):
    result = TestClient(create_app(store)).post(
        "/agent/query", json={"query": "leave", "k": 3, "explanation_method": "shap"}
    )
    assert result.status_code == 410


def test_legacy_shap_entry_point_uses_exact_method(monkeypatch):
    from backend.explainability import shap_attribution as module

    def answer(question, subset):
        source = subset[0]
        return [
            {"text": source["text"], "quote": source["text"], "source_id": source["id"]}
        ], {}

    monkeypatch.setattr(module, "generate_claims", answer)
    answer_text, values = module.shap_attribution(
        "leave", ["Annual leave is 18 days."], [0.8]
    )
    assert "18 days" in answer_text and values == [("Annual leave is 18 days.", 1.0)]


def test_legacy_shap_entry_point_rejects_unbounded_context():
    from backend.explainability.shap_attribution import shap_attribution

    with pytest.raises(ValueError):
        shap_attribution("leave", ["text"] * 5)


def test_legacy_shap_entry_point_rejects_misaligned_scores():
    from backend.explainability.shap_attribution import shap_attribution

    with pytest.raises(ValueError):
        shap_attribution("leave", ["text"], [0.1, 0.2])
