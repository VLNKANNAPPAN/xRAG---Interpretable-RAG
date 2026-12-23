"""Optional source sensitivity analysis. Not SHAP, LIME or proof of causality."""

from backend.explainability.similarity import semantic_similarity
from backend.verification.baseline import validate_claims


def source_ablation(question, sources, base_answer, generator, limit=3):
    results = []
    for source in sources[:limit]:
        remaining = [s for s in sources if s["id"] != source["id"]]
        if not remaining:
            results.append(
                {
                    "source_id": source["id"],
                    "answer_similarity": None,
                    "refused_without_source": True,
                    "note": "Only retrieved source; removing it leaves no context.",
                }
            )
            continue
        claims, usage = generator(question, remaining)
        accepted, rejected = validate_claims(claims, remaining)
        answer = " ".join(c["text"] for c in accepted) if not rejected else ""
        similarity = semantic_similarity(base_answer, answer) if answer else None
        results.append(
            {
                "source_id": source["id"],
                "usage": usage,
                "answer_similarity": similarity,
                "refused_without_source": not bool(answer),
            }
        )
    return results
