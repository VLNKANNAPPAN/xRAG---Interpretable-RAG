"""Evaluation accounting that preserves failures and distinguishes replay from human review."""

import hashlib
import math
import os
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def canonical_hash(path):
    return hashlib.sha256(
        path.read_text(encoding="utf-8").replace("\r\n", "\n").encode()
    ).hexdigest()


def provenance(dataset):
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256_lf": {
            p.relative_to(ROOT).as_posix(): canonical_hash(p)
            for folder in ("backend", "scripts")
            for p in sorted((ROOT / folder).rglob("*.py"))
        },
        "dataset_sha256_lf": canonical_hash(dataset),
        "packages": {
            name: version(name)
            for name in (
                "pydantic",
                "fastapi",
                "numpy",
                "sentence-transformers",
                "faiss-cpu",
                "openai",
                "torch",
            )
        },
        "fallback_used": False,
        "native_thread_limits": {
            key: os.getenv(key)
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
    }


def interval(success, total):
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return {
        "success": success,
        "total": total,
        "estimate": p,
        "wilson_95_interval": [max(0, center - half), min(1, center + half)],
    }


def replay_metrics(rows):
    completed = [r for r in rows if r["outcome"] == "completed"]
    published = [r for r in completed if r["predicted_status"] == "supported"]
    supported = [r for r in rows if r["gold_status"] == "supported"]
    unsupported = [r for r in rows if r["gold_status"] != "supported"]
    matrix = {
        gold: {
            predicted: 0
            for predicted in (
                "supported",
                "contradicted",
                "insufficient_evidence",
                "verification_unavailable",
            )
        }
        for gold in ("supported", "contradicted", "insufficient_evidence")
    }
    for row in rows:
        matrix[row["gold_status"]][row["predicted_status"]] += 1
    return {
        "completion": interval(len(completed), len(rows)),
        "candidate_publication_precision": interval(
            sum(r["gold_status"] == "supported" for r in published), len(published)
        ),
        "supported_candidate_coverage": interval(
            sum(
                r["outcome"] == "completed" and r["predicted_status"] == "supported"
                for r in supported
            ),
            len(supported),
        ),
        "unsupported_candidate_acceptance": interval(
            sum(
                r["outcome"] == "completed" and r["predicted_status"] == "supported"
                for r in unsupported
            ),
            len(unsupported),
        ),
        "exact_span_alignment_on_accepted": interval(
            sum(r.get("exact_spans", False) for r in published), len(published)
        ),
        "confusion_matrix": matrix,
        "human_answer_quality": None,
    }
