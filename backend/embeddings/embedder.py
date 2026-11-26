"""One lazy, cached embedding model shared by ingestion and retrieval."""

import os
from functools import lru_cache

import numpy as np

from backend.config import MODEL


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL, local_files_only=os.getenv("XRAG_LOCAL_MODELS_ONLY") == "1"
    )


def embed_texts(texts):
    if not texts:
        return np.empty(
            (0, get_model().get_sentence_embedding_dimension()), dtype="float32"
        )
    return np.asarray(
        get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False),
        dtype="float32",
    )
