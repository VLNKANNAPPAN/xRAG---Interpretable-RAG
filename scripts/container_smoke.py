"""HTTP container smoke without provider calls. Run create, restart backend, then verify."""

import argparse
import json
import os
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/api")
    parser.add_argument("--phase", choices=("create", "verify"), default="create")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/container-smoke.json")
    )
    args = parser.parse_args()
    key = os.environ.get("XRAG_API_KEY", "container-smoke")
    headers = {"Authorization": "Bearer " + key}
    with httpx.Client(base_url=args.url + "/", timeout=180, headers=headers) as client:
        assert client.get("health").status_code == 200
        if args.phase == "create":
            assert httpx.get(args.url + "/documents").status_code == 401
            content = "Container smoke policy: annual leave is 18 days.\r\n"
            uploaded = client.post(
                "upload",
                files={
                    "files": ("container-smoke.txt", content.encode(), "text/plain")
                },
            )
            assert uploaded.status_code == 200, uploaded.text
            version_id = uploaded.json()["documents"][0]["id"]
            page = client.get(f"documents/{version_id}/pages/1")
            assert page.json()["text"] == content
            # This CI service has no provider key. The failure remains a saved failure.
            answer = client.post("v1/query", json={"query": "How much annual leave?"})
            assert (
                answer.status_code == 503
                and answer.json()["answer"]["status"] == "failed"
            ), answer.text
            report = {
                "phase": "created",
                "version_id": version_id,
                "answer_id": answer.json()["answer"]["answer_id"],
                "snapshot": answer.json()["snapshot"],
                "provider_key_configured": False,
                "checks": [
                    "workspace auth",
                    "real tokenizer/embedding upload",
                    "retained exact page text",
                    "explicit saved provider-configuration failure",
                ],
            }
        else:
            report = json.loads(args.output.read_text(encoding="utf-8"))
            saved = client.get(f"answers/{report['answer_id']}")
            assert (
                saved.status_code == 200
                and saved.json()["snapshot"] == report["snapshot"]
            )
            assert any(
                d["id"] == report["version_id"] for d in client.get("documents").json()
            )
            report["phase"] = "verified_after_restart"
            report["checks"].extend(
                [
                    "corpus persisted after restart",
                    "immutable answer snapshot persisted after restart",
                ]
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Container smoke:", report["phase"])


if __name__ == "__main__":
    main()
