"""Bounded local HTTP integration check using synthetic text and the configured provider.

Run only against an account with available free quota; no retries or paid fallback.
The hard four-call budget covers both generation and verification.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.evaluation.protocol import provenance
from backend.generation.draft import generate_draft
from backend.generation.generator import ProviderError
from backend.main import create_app
from backend.store import Store
from backend.verification.semantic import LLMVerifier
from scripts.evaluate_verified import BudgetVerifier, CallBudget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/release-live-http-smoke.json")
    )
    output = parser.parse_args().output
    if output.exists():
        raise SystemExit("Choose an unused output; preserve previous live attempts")
    budget = CallBudget(4)
    report = {
        **provenance(Path("evaluation/development_suite.json")),
        "scope": "local HTTP integration smoke; synthetic data; no deployment",
        "provider_call_limit": 4,
        "rows": [],
        "checks": [],
        "human_answer_quality": None,
    }

    def generator(*args):
        budget.take()
        try:
            return generate_draft(*args)
        except ProviderError as exc:
            cause = exc.__cause__
            body = getattr(cause, "body", {})
            error = body.get("error", body) if isinstance(body, dict) else {}
            # This smoke sends synthetic text only; scrub the key before retaining
            # the provider's request-validation diagnostic for local investigation.
            message = str(error.get("message", "")) if isinstance(error, dict) else ""
            secret = os.getenv("GROQ_API_KEY")
            if secret:
                message = message.replace(secret, "[redacted]")
            report.setdefault("provider_diagnostics", []).append(
                {
                    "kind": exc.kind,
                    "exception_type": type(cause).__name__,
                    "http_status": getattr(cause, "status_code", None),
                    "synthetic_request_error": message[:1500],
                }
            )
            if exc.kind in (
                "rate_limit",
                "authentication",
                "not_configured",
                "model_unavailable",
            ):
                budget.blocked_reason = exc.kind
            raise

    try:
        with tempfile.TemporaryDirectory(prefix="xrag-http-smoke-") as directory:
            store = Store(directory)
            app = create_app(
                store,
                draft_generator=generator,
                verifier=BudgetVerifier(LLMVerifier(), budget),
            )
            with (
                patch.dict("os.environ", {"XRAG_API_KEY": "local-smoke-key"}),
                TestClient(app) as client,
            ):
                assert client.get("/documents").status_code == 401
                client.headers["Authorization"] = "Bearer local-smoke-key"
                text = "Employees receive 18 days of annual leave.\r\n"
                uploaded = client.post(
                    "/upload",
                    files={"files": ("smoke-policy.txt", text.encode(), "text/plain")},
                )
                assert uploaded.status_code == 200, uploaded.text
                version = uploaded.json()["documents"][0]["id"]
                assert (
                    client.get(f"/documents/{version}/pages/1").json()["text"] == text
                )
                report["checks"].extend(
                    [
                        "workspace auth",
                        "real model upload",
                        "exact CRLF page round trip",
                    ]
                )
                for question in (
                    "How many days of annual leave do employees receive?",
                    "What is the salary?",
                ):
                    response = client.post(
                        "/v1/query", json={"query": question, "k": 1}
                    )
                    detail = response.json()
                    report["rows"].append(
                        {
                            "question": question,
                            "http_status": response.status_code,
                            **detail,
                        }
                    )
                    answer_id = detail["answer"]["answer_id"]
                    assert client.get(f"/answers/{answer_id}").json() == detail
                    if budget.blocked_reason:
                        break
                assert report["rows"][0]["answer"]["status"] == "answered"
                assert report["rows"][1]["answer"]["status"] == "abstained"
                report["checks"].extend(
                    [
                        "supported answer",
                        "unanswerable abstention",
                        "immutable saved response round trip",
                    ]
                )
                report["passed"] = True
    except Exception as exc:  # noqa: BLE001 - retain failed attempts and known usage
        report["passed"] = False
        report["error_kind"] = type(exc).__name__
    finally:
        report["provider_calls_attempted"] = budget.used
        report["blocked_reason"] = budget.blocked_reason
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "provider_calls_attempted": budget.used,
                "statuses": [r.get("answer", {}).get("status") for r in report["rows"]],
            }
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
