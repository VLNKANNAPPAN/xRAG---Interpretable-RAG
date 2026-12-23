"""One lazy, cached embedding model shared by ingestion and retrieval."""

import hashlib
import json
import os
from functools import lru_cache
from importlib.metadata import version

import numpy as np

from backend.config import MODEL


class TokenLimitError(ValueError):
    pass


class EmbeddingError(ValueError):
    pass


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL,
        local_files_only=os.getenv("XRAG_LOCAL_MODELS_ONLY") == "1",
        revision=os.getenv("XRAG_EMBEDDING_REVISION") or None,
    )


def tokenizer_config():
    model = get_model()
    return model.tokenizer, int(model.max_seq_length), embedding_fingerprint()


@lru_cache(maxsize=1)
def embedding_fingerprint():
    model = get_model()
    import torch

    weights = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        weights.update(name.encode())
        weights.update(str((str(value.dtype), tuple(value.shape))).encode())
        weights.update(
            value.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    modules = [
        {
            "name": name,
            "class": type(module).__module__ + "." + type(module).__name__,
            "config": module.get_config_dict()
            if hasattr(module, "get_config_dict")
            else module.extra_repr(),
        }
        for name, module in model.named_children()
    ]
    config = {
        "model": MODEL,
        "requested_revision": os.getenv("XRAG_EMBEDDING_REVISION"),
        "resolved_revision": getattr(model[0].auto_model.config, "_commit_hash", None),
        "model_config": model[0].auto_model.config.to_dict(),
        "module_config": modules,
        "weights_sha256": weights.hexdigest(),
        "device": str(model.device),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "tokenizer": model.tokenizer.backend_tokenizer.to_str(),
        "max_seq_length": model.max_seq_length,
        "sentence_transformers": version("sentence-transformers"),
        "normalization": "unit_l2",
        "dtype": "float32",
        "format": 1,
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()


def embed_texts(texts):
    if not texts:
        return np.empty(
            (0, get_model().get_sentence_embedding_dimension()), dtype="float32"
        )
    model = get_model()
    encoded = model.tokenizer(texts, add_special_tokens=True, truncation=False)
    if any(len(ids) > model.max_seq_length for ids in encoded["input_ids"]):
        raise TokenLimitError(
            "Text exceeds the embedding sequence limit; shorten the question or re-ingest the document with the configured tokenizer"
        )
    return np.asarray(
        model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
        dtype="float32",
    )
