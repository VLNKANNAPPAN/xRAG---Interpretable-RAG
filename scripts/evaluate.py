"""Run real embeddings + FAISS, optionally the real generation path, in an isolated corpus.
python -m scripts.evaluate --mode retrieval --split test --output artifacts/retrieval-test.json
python -m scripts.evaluate --mode groq --split test --output artifacts/groq-test.json
python -m scripts.evaluate --review-report artifacts/groq-test.json --reviews reviews.json --output artifacts/reviewed-test.json
"""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from backend.config import MODEL
from backend.evaluation.metrics import retrieval_metrics, summarize_reviews
from backend.generation.generator import ProviderError
from backend.ingestion.chunker import chunk_documents
from backend.service import RagService
from backend.store import Store

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_mean(values):
    if not values:
        return None
    rng = np.random.default_rng(17)
    samples = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["retrieval", "groq"], default="retrieval")
    parser.add_argument("--delay-seconds", type=float, default=2.5)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/retrieval-test.json")
    )
    parser.add_argument("--review-report", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--min-recall", type=float)
    args = parser.parse_args()
    if args.review_report:
        report = json.loads(args.review_report.read_text(encoding="utf-8"))
        if report["mode"] != "groq" or report["provider_error_count"]:
            parser.error("Only a complete live Groq run can be human-scored")
        if not args.reviews:
            parser.error("--reviews is required with --review-report")
        report["human_evaluation"] = summarize_reviews(
            json.loads(args.reviews.read_text(encoding="utf-8")), report["rows"]
        )
    else:
        if not 1 <= args.k <= 10:
            parser.error("k must be between 1 and 10")
        corpus_path = ROOT / "evaluation/corpus.json"
        questions_path = ROOT / "evaluation/questions.json"
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        cases = [
            c
            for c in json.loads(questions_path.read_text(encoding="utf-8"))
            if c["split"] == args.split
        ]
        report = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "mode": args.mode,
            "split": args.split,
            "k": args.k,
            "embedding_model": MODEL,
            "generation_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
            if args.mode == "groq"
            else None,
            "python": platform.python_version(),
            "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
            "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
            "document_count": len(corpus),
            "question_count": len(cases),
            "provider_error_count": 0,
            "human_evaluation": None,
            "limitations": [
                "Small, authored fictional policy dataset; not representative of production traffic.",
                "Questions split before first run; test failures informed subsequent fixes, so reruns are regression evidence, not blind held-out quality estimates.",
                "Retrieval scores are not answer correctness or faithfulness.",
                "Generation quality remains unmeasured until independent human reviews are supplied.",
            ],
            "rows": [],
        }
        with tempfile.TemporaryDirectory(prefix="xrag-eval-") as temp:
            store = Store(temp)
            prepared = []
            for d in corpus:
                chunks, metadata = chunk_documents([{"text": d["text"], "page": 1}])
                prepared.append(
                    {
                        "id": d["id"],
                        "filename": d["filename"],
                        "chunks": chunks,
                        "metadata": metadata,
                    }
                )
            ingestion_started = time.perf_counter()
            store.add_documents(prepared)
            report["ingestion_ms"] = round(
                (time.perf_counter() - ingestion_started) * 1000, 2
            )
            t = time.perf_counter()
            store.snapshot()
            report["source_sha256"] = {
                p.relative_to(ROOT).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in [
                    ROOT / "backend/service.py",
                    ROOT / "backend/store.py",
                    ROOT / "backend/generation/generator.py",
                    ROOT / "backend/embeddings/embedder.py",
                    ROOT / "backend/ingestion/chunker.py",
                ]
            }
            report["cold_index_build_ms"] = round((time.perf_counter() - t) * 1000, 2)
            service = RagService(store)
            for case in cases:
                t = time.perf_counter()
                sources = store.search(case["question"], args.k)
                row = {
                    **case,
                    "retrieved_ids": [s["id"] for s in sources],
                    "retrieval_metrics": retrieval_metrics(
                        [s["id"] for s in sources], case["relevant_chunk_ids"], args.k
                    ),
                    "retrieval_ms": (time.perf_counter() - t) * 1000,
                    "sources": sources,
                }
                if args.mode == "groq":
                    try:
                        row["response"] = service.query(
                            case["question"], args.k, "groq"
                        )
                        print(
                            f"Evaluated {case['id']}: refused={row['response']['refused']}",
                            flush=True,
                        )
                        time.sleep(args.delay_seconds)
                    except ProviderError as exc:
                        row["provider_error"] = str(exc)
                        report["provider_error_count"] += 1
                        print(f"Provider failure for {case['id']}: {exc}", flush=True)
                report["rows"].append(row)
        measured = [
            r["retrieval_metrics"]
            for r in report["rows"]
            if r["retrieval_metrics"] is not None
        ]
        report["retrieval_question_count"] = len(measured)
        report["retrieval_summary"] = (
            {
                name: {
                    "mean": float(np.mean([m[name] for m in measured])),
                    "bootstrap_95_percent_ci": bootstrap_mean(
                        [m[name] for m in measured]
                    ),
                }
                for name in measured[0]
            }
            if measured
            else {}
        )
        report["warm_retrieval_latency_ms"] = {
            "p50": float(
                np.percentile([r["retrieval_ms"] for r in report["rows"]], 50)
            ),
            "p95": float(
                np.percentile([r["retrieval_ms"] for r in report["rows"]], 95)
            ),
        }
        if args.mode == "groq":
            successful = [r for r in report["rows"] if "response" in r]
            report["generation_summary"] = {
                "completed": len(successful),
                "refused": sum(r["response"]["refused"] for r in successful),
                "provider_tokens": sum(
                    r["response"]["usage"].get("total_tokens", 0) for r in successful
                ),
                "total_latency_ms": [
                    r["response"]["metrics"]["total_ms"] for r in successful
                ],
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "rows"}, indent=2
        )
    )
    print("Report:", args.output)
    if report["provider_error_count"]:
        raise SystemExit(2)
    if (
        args.min_recall is not None
        and report["retrieval_summary"]["recall_at_k"]["mean"] < args.min_recall
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
