"""Compatibility entry point backed by genuine exact source-level SHAP.
The supported HTTP API returns a richer report including score/baseline definitions.
"""

from backend.explainability.coalitions import MAX_SOURCES, explain_sources
from backend.generation.generator import generate_claims
from backend.service import RagService


def shap_attribution(query, chunks, similarities=None):
    if not 1 <= len(chunks) <= MAX_SOURCES:
        raise ValueError("Exact SHAP supports one to four retrieved chunks")
    if similarities is not None and len(similarities) != len(chunks):
        raise ValueError("Similarity scores must align with chunks")
    sources = [
        {
            "id": f"chunk:{i}",
            "source": f"chunk-{i + 1}",
            "text": text,
            "metadata": {},
            "similarity": float(similarities[i]) if similarities is not None else 0.0,
        }
        for i, text in enumerate(chunks)
    ]

    class FrozenSources:
        def search(self, question, k):
            return sources

    response = RagService(FrozenSources(), generate_claims).query(query, len(chunks))
    if response["refused"]:
        return None, []
    explanation = explain_sources(query, response, generate_claims, "shap")
    return response["answer"], [
        (s["text"], s["shap_value"]) for s in explanation["sources"]
    ]
