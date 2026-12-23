import hashlib
import json
from pathlib import Path

from scripts import capture_baseline

ROOT = Path(__file__).resolve().parents[1]


def test_historical_dataset_membership_and_fingerprints_are_frozen():
    manifest = json.loads((ROOT / "evaluation/manifest.json").read_text())
    for name in ("corpus", "questions"):
        assert (
            hashlib.sha256(
                json.dumps(
                    json.loads((ROOT / f"evaluation/{name}.json").read_text()),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
            ).hexdigest()
            == manifest["canonical_json_sha256"][name]
        )
    cases = json.loads((ROOT / "evaluation/questions.json").read_text())
    assert len({c["id"] for c in cases}) == len(cases)
    for split, ids in manifest["case_ids_by_split"].items():
        assert [c["id"] for c in cases if c["split"] == split] == ids
    assert len(manifest["case_ids_by_split"]["test"]) == 28
    assert manifest["split_roles"]["test"] == "historical_regression"
    assert manifest["locked_holdout_case_ids"] == []


def test_run_manifest_records_only_allowlisted_configuration(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "GROQ_API_KEY=local-provider-secret\nXRAG_API_KEY=workspace-secret\n"
        "GROQ_MODEL=fixture-model\nPRIVATE_SETTING=private-value\n"
    )
    monkeypatch.setattr(capture_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(
        capture_baseline,
        "git",
        lambda *args: "revision" if args[0] == "rev-parse" else "",
    )
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "environment-provider-secret")
    monkeypatch.setenv("UNRELATED_TOKEN", "unrelated-secret")
    report = capture_baseline.capture()
    serialized = json.dumps(report)
    for value in (
        "local-provider-secret",
        "workspace-secret",
        "private-value",
        "environment-provider-secret",
        "unrelated-secret",
    ):
        assert value not in serialized
    assert report["config"]["GROQ_MODEL"] == "fixture-model"
    assert report["execution"]["provider_calls"] == 0
