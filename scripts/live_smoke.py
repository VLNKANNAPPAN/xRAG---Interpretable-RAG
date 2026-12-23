"""Opt-in real-provider API smoke test, isolated from the user's stored corpus."""

import json
import os
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import MODEL
from backend.main import create_app
from backend.store import Store


def main():
    os.environ["XRAG_API_KEY"] = "isolated-smoke-test"
    checks = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="xrag-live-smoke-") as temp:
        store = Store(temp)
        client = TestClient(create_app(store))
        headers = {"Authorization": "Bearer isolated-smoke-test"}
        assert client.get("/documents").status_code == 401
        checks.append("workspace authentication")
        response = client.post(
            "/query", headers=headers, json={"query": "Annual leave?"}
        )
        assert response.status_code == 200 and response.json()["refused"]
        checks.append("empty corpus refusal")
        response = client.post(
            "/upload",
            headers=headers,
            files=[
                (
                    "files",
                    (
                        "policy.txt",
                        b"Orion employees receive 18 days of annual leave per year.",
                        "text/plain",
                    ),
                ),
                (
                    "files",
                    (
                        "backup.txt",
                        b"Full database backups run daily at 02:00 UTC.",
                        "text/plain",
                    ),
                ),
            ],
        )
        assert response.status_code == 200
        checks.append("atomic two-document upload")
        response = client.post(
            "/query",
            headers=headers,
            json={"query": "How many annual leave days do Orion employees receive?"},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert (
            not data["refused"]
            and "18" in data["answer"]
            and data["citations"][0]["source"] == "policy.txt"
        )
        checks.append("live grounded answer and citation")
        response = client.post(
            "/query", headers=headers, json={"query": "What is the CEO salary?"}
        )
        assert response.status_code == 200 and response.json()["refused"]
        checks.append("live unanswerable refusal")
        response = client.get("/documents", headers=headers)
        assert response.status_code == 200 and len(response.json()) == 2
        checks.append("direct document list")
        response = client.post(
            "/query",
            headers=headers,
            json={
                "query": "How many days of annual leave?",
                "explain_sources": True,
                "k": 2,
            },
        )
        assert response.status_code == 200, response.text
        assert len(response.json()["source_ablation"]) == 2
        checks.append("live optional source ablation")
        assert len(Store(temp).documents()) == 2
        checks.append("metadata persistence across store restart")
    report = {
        "checks": checks,
        "passed": len(checks),
        "embedding_model": MODEL,
        "generation_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "scope": "TestClient exercises the real application and provider in an isolated store; browser/HTTP UI is checked separately.",
    }
    path = Path("artifacts/live-smoke.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
