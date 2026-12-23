import hashlib
import re

import numpy as np
import pytest

from backend.store import Store
from tests.fakes import Tokenizer


@pytest.fixture
def store(tmp_path, monkeypatch):
    # Deliberately synthetic embeddings for deterministic contract tests only.
    # Real semantic retrieval is assessed separately by scripts.evaluate.
    def fake_embed(texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % 64
                vectors[i, slot] += 1
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norm, 1e-9)

    monkeypatch.setattr("backend.store.embed_texts", fake_embed)
    monkeypatch.setattr(
        "backend.store.embedding_fingerprint", lambda: "test-embedding-v1"
    )
    monkeypatch.setattr(
        "backend.store.tokenizer_config",
        lambda: (Tokenizer(), 128, "test-embedding-v1"),
    )
    return Store(tmp_path / "corpus")


@pytest.fixture
def populated(store):
    store.add_documents(
        [
            {
                "id": "leave",
                "filename": "policy.txt",
                "chunks": ["Employees receive 18 days of annual leave."],
                "metadata": [{"page": 2}],
            }
        ]
    )
    return store
