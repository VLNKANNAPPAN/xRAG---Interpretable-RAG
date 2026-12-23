"""Capture a local, secret-free run manifest without loading models or calling providers.

Existing reports are fingerprinted, not overwritten. Use a new output path per run.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
# Only these non-secret settings may be recorded. Never serialize the environment.
CONFIG_DEFAULTS = {
    "GROQ_MODEL": "openai/gpt-oss-20b",
    "XRAG_GENERATION_MODE": "groq",
    "XRAG_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "XRAG_LOCAL_MODELS_ONLY": "0",
    "XRAG_MAX_UPLOAD_BYTES": "10485760",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8"
    ).strip()


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture():
    local = dotenv_values(ROOT / ".env", interpolate=False)
    tracked = git("ls-files").splitlines()
    paths = [
        name
        for name in tracked
        if name.startswith(
            (
                "backend/",
                "scripts/",
                "tests/",
                "evaluation/",
                "artifacts/",
                "frontend/src/",
            )
        )
        or name
        in (
            "requirements.txt",
            "requirements-dev.txt",
            "pytest.ini",
            "frontend/package.json",
            "frontend/package-lock.json",
            ".env.example",
        )
    ]
    return {
        "manifest_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code_revision": git("rev-parse", "HEAD"),
        "tracked_changes": git("diff", "--name-only", "HEAD").splitlines(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(
            sorted(
                (d.metadata["Name"], d.version)
                for d in distributions()
                if d.metadata["Name"]
            )
        ),
        "config": {
            key: os.environ.get(key, local.get(key) or default)
            for key, default in CONFIG_DEFAULTS.items()
        },
        "file_sha256": {
            name: fingerprint(ROOT / name) for name in paths if (ROOT / name).is_file()
        },
        "execution": {
            "provider_calls": 0,
            "model_loaded": False,
            "fallback_used": False,
        },
        "limitations": [
            "Configuration and package inventory only; not a model quality evaluation.",
            "Model identifiers are configuration, not a pinned downloaded weight revision.",
            "Historical reports are fingerprinted and retain their original dates and scope.",
            "Untracked files and workspace document contents are excluded.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = capture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(f"Manifest saved: {args.output}")


if __name__ == "__main__":
    main()
