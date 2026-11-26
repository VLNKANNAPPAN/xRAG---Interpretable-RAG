"""Opt-in, real-provider source-attribution experiments on an isolated fictional corpus."""

import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from backend.explainability.coalitions import explain_sources, semantic_retention
from backend.generation.generator import generate_claims
from backend.service import RagService
from backend.store import Store

CASES = [
    {
        "name": "support_and_irrelevant",
        "question": "How many annual leave days does the current policy allow?",
        "documents": [
            (
                "current",
                "current.txt",
                "Current approved policy: employees receive 18 days of annual leave.",
            ),
            ("office", "office.txt", "The office is located in Chennai."),
            ("backup", "backup.txt", "Database backups run at 02:00 UTC."),
        ],
    },
    {
        "name": "redundant_evidence",
        "question": "How many annual leave days are allowed?",
        "documents": [
            ("one", "policy-one.txt", "Employees receive 18 days of annual leave."),
            (
                "two",
                "policy-two.txt",
                "The annual leave entitlement for employees is 18 days.",
            ),
            ("office", "office.txt", "The office is located in Chennai."),
        ],
    },
    {
        "name": "complementary_evidence",
        "question": "How many annual leave days and remote-work days per week are allowed?",
        "documents": [
            ("leave", "leave.txt", "Employees receive 18 days of annual leave."),
            (
                "remote",
                "remote.txt",
                "Employees may work remotely for 3 days per week.",
            ),
            ("office", "office.txt", "The office is located in Chennai."),
        ],
    },
    {
        "name": "superseded_conflict",
        "question": "How many annual leave days does the current approved policy allow?",
        "documents": [
            (
                "current",
                "current.txt",
                "Current approved policy: employees receive 18 days of annual leave.",
            ),
            (
                "archive",
                "archive.txt",
                "Archived and superseded policy from last year: employees received 12 days of annual leave. This is not the current approved policy.",
            ),
            ("office", "office.txt", "The office is located in Chennai."),
        ],
    },
]


def main():
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "method": "shap.ExactExplainer and lime.lime_base.LimeBase over actual LLM coalition responses",
        "generation_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        "cases": [],
        "limitations": [
            "Small authored behavioral experiments, not a representative quality benchmark.",
            "Values explain semantic answer retention, not correctness or hidden-token mechanisms.",
            "SHAP reconstruction is an algebraic check, not a validation that the target score captures truth.",
        ],
    }
    for case in CASES:
        print("Running", case["name"], flush=True)
        with tempfile.TemporaryDirectory(prefix="xrag-attribution-") as directory:
            store = Store(directory)
            store.add_documents(
                [
                    {
                        "id": i,
                        "filename": name,
                        "chunks": [text],
                        "metadata": [{"page": 1}],
                    }
                    for i, name, text in case["documents"]
                ]
            )
            answer = RagService(store).query(case["question"], 3)
            if answer["refused"]:
                raise RuntimeError("Controlled answerable case was refused")

            def paced(q, s):
                claims, usage = generate_claims(q, s)
                time.sleep(1.0)
                return claims, usage

            explanation = explain_sources(case["question"], answer, paced, "both")
            top = max(explanation["sources"], key=lambda s: s["shap_value"])
            removed = next(
                row
                for row in explanation["coalitions"]
                if set(row["source_ids"])
                == {
                    s["id"] for s in answer["top_chunks"] if s["id"] != top["source_id"]
                }
            )
            row = {
                "name": case["name"],
                "question": case["question"],
                "response": answer,
                "explanation": explanation,
                "top_shap_source": top["source_id"],
                "top_source_deletion_score_drop": 1 - removed["score"],
            }
            assert explanation["coalition_count"] == 8
            assert explanation["additional_generation_calls"] == 6
            assert explanation["shap"]["additivity_error"] < 1e-8
            report["cases"].append(row)
            output = Path("artifacts/attribution-live.json")
            output.parent.mkdir(exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                case["name"],
                "SHAP",
                [
                    (s["source_id"], round(s["shap_value"], 4))
                    for s in explanation["sources"]
                ],
                "LIME R2",
                round(explanation["lime"]["weighted_r_squared"], 4),
                flush=True,
            )
    report["similarity_counterexamples"] = {
        "reference": "Employees receive 18 days of annual leave.",
        "answers": [
            "Employees receive 999 days of annual leave.",
            "Employees do not receive 18 days of annual leave.",
            "The office is located in Chennai.",
        ],
        "scores": semantic_retention(
            "Employees receive 18 days of annual leave.",
            [
                "Employees receive 999 days of annual leave.",
                "Employees do not receive 18 days of annual leave.",
                "The office is located in Chennai.",
            ],
        ),
    }
    Path("artifacts/attribution-live.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("Completed", len(report["cases"]), "real-provider experiments", flush=True)


if __name__ == "__main__":
    main()
