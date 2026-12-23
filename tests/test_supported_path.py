"""Exercise the direct API with retired dependencies blocked in a fresh process."""

import os
import subprocess
import sys
from pathlib import Path


def test_direct_flow_without_langgraph_or_archived_modules():
    script = """
import importlib.abc
import sys
import tempfile

class NoRetiredImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"langgraph", "experiments"}:
            raise AssertionError("Retired dependency imported: " + fullname)

sys.meta_path.insert(0, NoRetiredImports())

import numpy as np
from fastapi.testclient import TestClient
import backend.store
from backend.main import create_app
from tests.fakes import Tokenizer

backend.store.embed_texts = lambda texts: np.ones((len(texts), 8), dtype="float32") / np.sqrt(8)
backend.store.embedding_fingerprint = lambda: "test-embedding-v1"
backend.store.tokenizer_config = lambda: (Tokenizer(), 128, "test-embedding-v1")
def generator(question, sources):
    if "salary" in question:
        return [], {}
    s = sources[0]
    return [{"text": s["text"], "quote": s["text"], "source_id": s["id"]}], {"total_tokens": 4}

with tempfile.TemporaryDirectory() as directory:
    store = backend.store.Store(directory)
    with TestClient(create_app(store, generator)) as client:
        assert client.post("/query", json={"query": "leave"}).json()["refused"]
        assert client.post("/upload", files={"files": ("policy.txt", b"Annual leave is 18 days.", "text/plain")}).status_code == 200
        result = client.post("/query", json={"query": "leave"}).json()
        assert not result["refused"] and result["citations"][0]["source"] == "policy.txt"
        assert client.post("/query", json={"query": "salary"}).json()["refused"]
        assert client.post("/agent/query", json={"query": "leave"}).status_code == 410
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "XRAG_API_KEY": "", "XRAG_GENERATION_MODE": "groq"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
