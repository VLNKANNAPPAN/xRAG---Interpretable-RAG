import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.contracts import ExplanationRequest, VerifiedQueryRequest
from backend.explainability.jobs import ExperimentError, JobManager, run_experiment
from backend.main import create_app
from backend.verified_service import VerifiedService
from tests.test_ingestion_versions import document
from tests.test_verified_path import FixtureVerifier, generator_for


def saved(store, count=2):
    for i in range(count):
        store.add_documents(
            [document(store, f"Policy {i} grants {18 + i} days.", f"policy-{i}.txt")]
        )
    return VerifiedService(store, generator_for(), FixtureVerifier()).query(
        VerifiedQueryRequest(query="Leave?", k=5)
    )


def test_conditional_experiment_never_retrieves_or_changes_snapshot(store, monkeypatch):
    detail = saved(store)
    original_ids = set(detail.snapshot.generation_source_ids)
    store.add_documents([document(store, "Changed material.", "changed.txt")])
    monkeypatch.setattr(
        store,
        "search",
        lambda *args, **kwargs: pytest.fail("Explanation reran retrieval"),
    )
    monkeypatch.setattr(
        "backend.explainability.jobs.semantic_retention",
        lambda reference, answers: [0.5] * len(answers),
    )
    seen = []

    def generator(question, sources, facets):
        seen.append({s["id"] for s in sources})
        return generator_for()(question, sources, facets)

    request = ExplanationRequest(groups=((detail.snapshot.generation_source_ids[0],),))
    result = run_experiment(detail, request, generator, FixtureVerifier())
    assert result["conditional"] and len(result["fixed_source_ids"]) == 1
    assert result["snapshot_id"] == detail.snapshot.snapshot_id
    assert seen and all(context <= original_ids for context in seen)
    assert result["baseline"] == 0.5 and result["full_context_score"] == 1


def test_fixed_claim_mode_holds_claim_and_other_context_fixed(store):
    detail = saved(store)
    original = detail.answer.published_claims[0]
    key = original.claim.evidence[0].passage_id
    request = ExplanationRequest(
        mode="claim_support_attribution",
        groups=((key,),),
        claim_id=original.claim.claim_id,
    )
    result = run_experiment(detail, request, generator_for(), FixtureVerifier())
    assert result["mode"] == "claim_support_attribution"
    assert result["additional_generation_calls"] == 0
    assert result["baseline"] == 0 and result["full_context_score"] == 1
    assert result["shap"]["values"] == pytest.approx([1])


def test_failed_coalition_is_not_a_zero_score_and_original_answer_survives(store):
    detail = saved(store)

    def fail(*args):
        raise RuntimeError("private-provider-error")

    request = ExplanationRequest(groups=((detail.snapshot.generation_source_ids[0],),))
    with pytest.raises(ExperimentError) as error:
        run_experiment(detail, request, fail, FixtureVerifier())
    assert error.value.diagnostics["valid_attribution"] is False
    assert "shap" not in error.value.diagnostics
    assert "private-provider-error" not in str(error.value)
    assert store.answer(detail.answer.answer_id) == detail.model_dump(mode="json")


def test_restart_marks_interrupted_jobs_incomplete(store):
    detail = saved(store, 1)
    with store.connect() as db:
        db.execute(
            "INSERT INTO explanation_jobs VALUES(?,?,?,?,?,?,?)",
            (
                "interrupted",
                detail.answer.answer_id,
                "running",
                "2026-12-23T00:00:00Z",
                "{}",
                None,
                None,
            ),
        )
    manager = JobManager(store)
    try:
        assert manager.get("interrupted")["state"] == "incomplete"
        assert store.answer(detail.answer.answer_id) is not None
    finally:
        manager.close()


def test_job_api_returns_promptly_and_persists_result(store, monkeypatch):
    detail = saved(store)
    entered, release = threading.Event(), threading.Event()

    def generator(question, sources, facets):
        entered.set()
        assert release.wait(10)
        return generator_for()(question, sources, facets)

    monkeypatch.setattr(
        "backend.explainability.jobs.semantic_retention",
        lambda reference, answers: [0.5] * len(answers),
    )
    app = create_app(store, draft_generator=generator, verifier=FixtureVerifier())
    with TestClient(app) as client:
        response = client.post(
            f"/answers/{detail.answer.answer_id}/explanations",
            json={"groups": [[detail.snapshot.generation_source_ids[0]]]},
        )
        assert response.status_code == 202
        assert entered.wait(10)
        job_id = response.json()["id"]
        assert client.get(f"/explanations/{job_id}").json()["state"] == "running"
        progress = client.get(f"/explanations/{job_id}").json()["result"]
        assert (
            progress["in_flight"] == "generation"
            and progress["calls"]["generation"] == 1
        )
        release.set()
        for _ in range(100):
            job = client.get(f"/explanations/{job_id}").json()
            if job["state"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert job["state"] == "completed", job
        assert job["result"]["answer_id"] == detail.answer.answer_id
        listed = client.get(f"/answers/{detail.answer.answer_id}/explanations").json()
        assert listed[0]["id"] == job_id and listed[0]["state"] == "completed"
        assert client.get(
            f"/answers/{detail.answer.answer_id}"
        ).json() == detail.model_dump(mode="json")


def test_queue_is_bounded_and_invalid_feature_ids_are_rejected(store, monkeypatch):
    detail = saved(store, 1)
    manager = JobManager(store, generator_for(), FixtureVerifier())
    monkeypatch.setattr(manager.executor, "submit", lambda *args: None)
    try:
        with pytest.raises(ValueError, match="original experiment context"):
            manager.submit(
                detail.answer.answer_id,
                ExplanationRequest(groups=(("invented-source",),)),
            )
        request = ExplanationRequest(
            groups=((detail.snapshot.generation_source_ids[0],),)
        )
        for _ in range(8):
            manager.submit(detail.answer.answer_id, request)
        with pytest.raises(RuntimeError, match="queue is full"):
            manager.submit(detail.answer.answer_id, request)
    finally:
        manager.close()


def test_more_than_four_features_are_rejected_without_smaller_k_substitution(store):
    detail = saved(store, 5)
    with TestClient(create_app(store)) as client:
        response = client.post(
            f"/answers/{detail.answer.answer_id}/explanations",
            json={"groups": [[key] for key in detail.snapshot.generation_source_ids]},
        )
    assert response.status_code == 422
