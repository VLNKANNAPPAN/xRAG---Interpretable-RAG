"""Run authored-candidate ablations or real end-to-end generation in an isolated corpus.

Replay labels are self-authored and do not establish independent human answer quality.
Live-provider calls require an explicit bounded --max-provider-calls value.
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from backend.contracts import DraftClaim, VerifiedQueryRequest
from backend.evaluation.protocol import provenance, replay_metrics
from backend.generation.draft import generate_draft
from backend.generation.generator import ProviderError
from backend.store import Store
from backend.verification.baseline import validate_claims
from backend.verification.quantities import deterministic_checks
from backend.verification.semantic import LLMVerifier, NLIVerifier
from backend.verification.spans import resolve_claim
from backend.verified_service import VerifiedService, assess

ROOT = Path(__file__).resolve().parents[1]


def load_suite(store, suite):
    prepared = []
    for record in suite["documents"]:
        item = store.prepare_document(
            record["filename"],
            [{"page": 1, "text": record["text"]}],
            record["text_digest"],
            record["metadata"],
        )
        item["id"] = record["id"]
        item["version_metadata"]["version_id"] = record["id"]
        prepared.append(item)
    store.add_documents(prepared)
    return [{**row, "similarity": 0.0} for row in store.snapshot()[1]]


class CallBudget:
    def __init__(self, limit):
        self.limit, self.used, self.skipped = limit, 0, 0
        self.blocked_reason = None

    def take(self):
        if self.blocked_reason or self.used >= self.limit:
            self.skipped += 1
            raise ProviderError("Evaluation provider-call budget exhausted")
        self.used += 1


class BudgetVerifier:
    def __init__(self, backend, budget):
        self.backend, self.budget = backend, budget
        self.identity, self.version = backend.identity, backend.version

    def verify(self, *args):
        if isinstance(self.backend, LLMVerifier):
            self.budget.take()
        try:
            return self.backend.verify(*args)
        except ProviderError as exc:
            if exc.kind in (
                "rate_limit",
                "authentication",
                "not_configured",
                "model_unavailable",
            ):
                self.budget.blocked_reason = exc.kind
            raise

    def configuration(self):
        return {
            "kind": type(self.backend).__name__,
            **(
                self.backend.configuration()
                if hasattr(self.backend, "configuration")
                else {}
            ),
        }


def evaluate_replay(case, sources, component, verifier):
    by_id = {s["id"]: s for s in sources}
    candidate = DraftClaim.model_validate(case["candidate"])
    evidence = [by_id[key + ":0"] for key in case["source_ids"]]
    alternatives = [by_id[key + ":0"] for key in case["alternative_source_ids"]]
    if component == "legacy":
        first = candidate.evidence[0]
        accepted, rejected = validate_claims(
            [
                {
                    "text": candidate.text,
                    "source_id": first.source_id,
                    "quote": first.quote,
                }
            ],
            evidence,
        )
        _, errors = resolve_claim(candidate, case["id"], evidence)
        return {
            "predicted_status": "supported"
            if accepted and not rejected
            else "insufficient_evidence",
            "reason": "; ".join(rejected)
            or "Historical gate accepted this candidate; this is not semantic proof",
            "exact_spans": not errors,
            "usage": {},
        }
    if component == "deterministic":
        _, errors = resolve_claim(candidate, case["id"], evidence)
        status, reason = deterministic_checks(candidate)
        return {
            "predicted_status": "insufficient_evidence"
            if errors
            else status or "supported",
            "reason": "; ".join(errors) or reason,
            "exact_spans": not errors,
            "usage": {},
        }
    row, usage = assess(
        candidate,
        case["id"],
        evidence,
        alternatives,
        verifier,
        {**case["filters"], "_question": case["question"]},
    )
    return {
        "predicted_status": row.verification.status,
        "reason": row.verification.reason,
        "exact_spans": row.verification.deterministic_checks.get(
            "span_alignment", False
        ),
        "assessment": row.model_dump(mode="json"),
        "usage": usage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "evaluation/development_suite.json"
    )
    parser.add_argument(
        "--component",
        choices=("legacy", "deterministic", "llm", "nli"),
        default="deterministic",
    )
    parser.add_argument("--mode", choices=("replay", "end-to-end"), default="replay")
    parser.add_argument("--retrieval", choices=("dense", "hybrid"), default="dense")
    parser.add_argument("--max-provider-calls", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--delay-seconds", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.delay_seconds <= 30:
        parser.error("--delay-seconds must be between 0 and 30")
    if (
        args.component == "llm"
        and args.max_provider_calls <= 0
        or args.mode == "end-to-end"
        and args.max_provider_calls <= 0
    ):
        parser.error("Live provider work requires --max-provider-calls > 0")
    if args.mode == "end-to-end" and args.component in ("legacy", "deterministic"):
        parser.error("End-to-end publication requires a semantic verifier")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    cases = suite["cases"]
    if args.case_ids:
        if not set(args.case_ids) <= {case["id"] for case in cases}:
            parser.error("Unknown --case-ids selection")
        cases = [case for case in cases if case["id"] in args.case_ids]
    cases = cases[: args.limit]
    budget = CallBudget(args.max_provider_calls)
    backend = LLMVerifier() if args.component != "nli" else NLIVerifier()
    verifier = BudgetVerifier(backend, budget)
    report = {
        **provenance(args.suite),
        "mode": args.mode,
        "component": args.component,
        "dataset_scope": suite["scope"],
        "annotation_status": suite["manifest"]["annotation_status"],
        "split": "dev",
        "model": backend.identity,
        "verifier_version": backend.version,
        "retrieval_method": args.retrieval,
        "repair_enabled": False,
        "configuration": {
            key: os.getenv(key)
            for key in (
                "XRAG_EMBEDDING_MODEL",
                "XRAG_EMBEDDING_REVISION",
                "XRAG_LOCAL_MODELS_ONLY",
                "XRAG_NLI_MODEL",
                "XRAG_NLI_REVISION",
                "XRAG_NLI_THRESHOLD",
                "GROQ_MODEL",
                "XRAG_VERIFIER_MODEL",
            )
        },
        "rows": [],
        "limitations": [
            "Self-authored synthetic development cases; independent human adjudication remains pending.",
            "Replay evaluates provided candidates, not the generator's ability to produce a complete correct answer.",
            "All attempted cases and unavailable checks remain visible. No holdout tuning or blind generalization claim.",
            "The legacy adapter uses the first cited quote because the historical generator supported one quote per claim.",
        ],
    }
    report["case_selection"] = [case["id"] for case in cases]
    with tempfile.TemporaryDirectory(prefix="xrag-verified-eval-") as directory:
        store = Store(directory)
        sources = load_suite(store, suite)
        report["embedding_fingerprint"] = store.fingerprint

        def generator(question, context, facets):
            budget.take()
            try:
                return generate_draft(question, context, facets)
            except ProviderError as exc:
                if exc.kind in (
                    "rate_limit",
                    "authentication",
                    "not_configured",
                    "model_unavailable",
                ):
                    budget.blocked_reason = exc.kind
                raise

        service = VerifiedService(store, generator, verifier)
        for case in cases:
            prior_calls = budget.used
            started = time.perf_counter()
            row = {
                "id": case["id"],
                "family": case["family"],
                "category": case["category"],
                "question": case["question"],
                "gold_status": case["gold_status"],
            }
            try:
                if args.mode == "replay":
                    row.update(evaluate_replay(case, sources, args.component, verifier))
                    row["outcome"] = (
                        "failed"
                        if row["predicted_status"] == "verification_unavailable"
                        else "completed"
                    )
                else:
                    detail = service.query(
                        VerifiedQueryRequest(
                            query=case["question"],
                            requested_facets=(case["facet"],),
                            filters=case["filters"],
                            retrieval_method=args.retrieval,
                        )
                    )
                    row.update(
                        response=detail.model_dump(mode="json"),
                        outcome="failed"
                        if detail.answer.status == "failed"
                        else "completed",
                    )
            except Exception as exc:  # noqa: BLE001 - preserve failed cases in the denominator
                row.update(
                    outcome="failed",
                    predicted_status="verification_unavailable",
                    error_type=type(exc).__name__,
                    error="Evaluation stage could not complete",
                )
            row["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
            report["rows"].append(row)
            print(f"{case['id']}: {row['outcome']}", flush=True)
            if budget.used > prior_calls and args.delay_seconds:
                time.sleep(args.delay_seconds)
    report["provider_budget"] = {
        "limit": budget.limit,
        "attempted_calls": budget.used,
        "skipped_calls": budget.skipped,
        "blocked_reason": budget.blocked_reason,
        "pacing_seconds": args.delay_seconds,
    }
    report["metrics"] = (
        replay_metrics(report["rows"])
        if args.mode == "replay"
        else {
            "attempted": len(cases),
            "completed": sum(r["outcome"] == "completed" for r in report["rows"]),
            "human_answer_quality": None,
        }
    )
    report["release_decision"] = (
        "qualified development demonstration; independent validation and locked holdout not completed"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Report: {args.output}")
    if any(r["outcome"] == "failed" for r in report["rows"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
