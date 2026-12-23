from types import SimpleNamespace

import torch

from backend.embeddings import embedder


def test_fingerprint_changes_when_weights_or_pooling_configuration_change(monkeypatch):
    class Module:
        def __init__(self):
            self.pooling = "mean"

        def get_config_dict(self):
            return {"pooling": self.pooling}

    class Model:
        max_seq_length, device = 128, "cpu"
        tokenizer = SimpleNamespace(
            backend_tokenizer=SimpleNamespace(to_str=lambda: "fixture-tokenizer")
        )

        def __init__(self):
            self.value, self.module = 1.0, Module()

        def __getitem__(self, index):
            return SimpleNamespace(
                auto_model=SimpleNamespace(
                    config=SimpleNamespace(_commit_hash="fixed", to_dict=dict)
                )
            )

        def state_dict(self):
            return {"weights": torch.tensor([self.value])}

        def named_children(self):
            return [("pool", self.module)]

    model = Model()
    monkeypatch.setattr(embedder, "get_model", lambda: model)
    try:
        embedder.embedding_fingerprint.cache_clear()
        original = embedder.embedding_fingerprint()
        model.value = 2.0
        embedder.embedding_fingerprint.cache_clear()
        changed_weights = embedder.embedding_fingerprint()
        model.module.pooling = "cls"
        embedder.embedding_fingerprint.cache_clear()
        changed_pooling = embedder.embedding_fingerprint()
        assert len({original, changed_weights, changed_pooling}) == 3
    finally:
        embedder.embedding_fingerprint.cache_clear()
