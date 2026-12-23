"""Dense / FTS fusion / optional cross-encoder comparison on canonical development evidence."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from backend.evaluation.metrics import retrieval_metrics
from backend.evaluation.protocol import provenance
from backend.search import reranker
from backend.store import Store
from scripts.evaluate_verified import ROOT, load_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "evaluation/development_suite.json"
    )
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    report = {
        **provenance(args.suite),
        "scope": suite["scope"],
        "rows": [],
        "reranker_retained_by_default": False,
    }
    with tempfile.TemporaryDirectory(prefix="xrag-retrieval-comparison-") as directory:
        store = Store(directory)
        started = time.perf_counter()
        load_suite(store, suite)
        report.update(
            cold_ingestion_ms=round((time.perf_counter() - started) * 1000, 2),
            embedding_fingerprint=store.fingerprint,
            fts5_available=store.fts_available,
        )
        for case in suite["cases"]:
            relevant = (
                [
                    key + ":0"
                    for key in case["source_ids"]
                    + (
                        case["alternative_source_ids"]
                        if case["category"] == "source_conflict"
                        else []
                    )
                ]
                if case["gold_status"] != "insufficient_evidence"
                else []
            )
            for method in (
                ("dense", "hybrid", "hybrid_reranked")
                if args.rerank
                else ("dense", "hybrid")
            ):
                started = time.perf_counter()
                row = {"id": case["id"], "method": method, "relevant_ids": relevant}
                try:
                    results = store.search(
                        case["question"],
                        20 if method.endswith("reranked") else 5,
                        "hybrid" if method.startswith("hybrid") else "dense",
                        case["filters"],
                    )
                    if method.endswith("reranked") and results:
                        scores = reranker().predict(
                            [(case["question"], s["text"]) for s in results]
                        )
                        results = [
                            s
                            for s, _ in sorted(
                                zip(results, scores), key=lambda pair: -float(pair[1])
                            )
                        ][:5]
                    ids = [s["id"] for s in results]
                    row.update(
                        outcome="completed",
                        retrieved_ids=ids,
                        metrics=retrieval_metrics(ids, relevant, 5),
                    )
                except Exception as exc:  # noqa: BLE001 - record every failed evaluation attempt
                    row.update(outcome="failed", error_type=type(exc).__name__)
                row["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
                report["rows"].append(row)
    report["summary"] = {}
    for method in dict.fromkeys(r["method"] for r in report["rows"]):
        rows = [r for r in report["rows"] if r["method"] == method]
        measured = [
            r["metrics"]
            for r in rows
            if r["outcome"] == "completed" and r["metrics"] is not None
        ]
        report["summary"][method] = {
            "attempted": len(rows),
            "completed": sum(r["outcome"] == "completed" for r in rows),
            "questions_with_canonical_evidence": len(measured),
            "means": {
                key: sum(m[key] for m in measured) / len(measured)
                for key in measured[0]
            }
            if measured
            else {},
        }
    report["limitations"] = [
        "Authored development data and annotations; no locked holdout or independent transfer claim.",
        "Downstream generation/support precision requires a separate live end-to-end evaluation.",
        "Reranking remains optional research until validation shows useful downstream improvement.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    if any(r["outcome"] == "failed" for r in report["rows"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
