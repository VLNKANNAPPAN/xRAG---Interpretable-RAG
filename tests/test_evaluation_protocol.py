import json
from pathlib import Path

from backend.contracts import DraftClaim
from backend.evaluation.protocol import interval, replay_metrics
from scripts.build_development_suite import build


def test_failed_attempts_stay_in_coverage_denominators():
    rows = [
        {
            "gold_status": "supported",
            "predicted_status": "supported",
            "outcome": "completed",
            "exact_spans": True,
        },
        {
            "gold_status": "supported",
            "predicted_status": "verification_unavailable",
            "outcome": "failed",
        },
        {
            "gold_status": "contradicted",
            "predicted_status": "verification_unavailable",
            "outcome": "failed",
        },
    ]
    metrics = replay_metrics(rows)
    assert metrics["completion"]["estimate"] == 1 / 3
    assert metrics["supported_candidate_coverage"]["estimate"] == 0.5
    assert metrics["candidate_publication_precision"]["estimate"] == 1
    assert metrics["confusion_matrix"]["contradicted"]["verification_unavailable"] == 1
    assert metrics["human_answer_quality"] is None
    assert interval(0, 0) is None


def test_development_cases_have_exact_self_labelled_evidence_and_family_groups():
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "evaluation/development_suite.json"
        ).read_text(encoding="utf-8")
    )
    assert len(data["cases"]) == 60 and len({c["id"] for c in data["cases"]}) == 60
    assert data["manifest"]["locked_holdout_ids"] == []
    records = {d["id"]: d for d in data["documents"]}
    assert len({c["family"] for c in data["cases"]}) == 12
    for case in data["cases"]:
        assert case["split"] == "dev" and "pending" in case["annotation"]
        claim = DraftClaim.model_validate(case["candidate"])
        for evidence in claim.evidence:
            record = records[evidence.source_id.rsplit(":", 1)[0]]
            assert record["text"][evidence.start : evidence.end] == evidence.quote
    assert {c["id"] for c in build()["cases"]} == {c["id"] for c in data["cases"]}
