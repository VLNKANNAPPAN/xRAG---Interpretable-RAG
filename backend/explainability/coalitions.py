"""Genuine SHAP and LIME for a finite source-presence game.
All 2**n coalitions are measured once and shared by both explainers. The target
is validated-answer semantic retention, not correctness or token probability.
"""

import time
from itertools import product

import numpy as np

from backend.embeddings.embedder import embed_texts
from backend.generation.generator import ProviderError
from backend.verification.baseline import validate_claims

MAX_SOURCES = 4
LIMITATIONS = [
    "Explains validated-answer semantic retention relative to this answer, not factual correctness, causal influence on hidden model states, or hallucination probability.",
    "Retrieval is frozen: these values explain the generator plus evidence gate conditional on the selected retrieved chunks; they do not explain the retriever.",
    "The empty-context baseline is the application's refusal (score zero); the original full-context answer is reused as the reference (score one).",
    "Cosine similarity can miss negation, numeric or entity contradictions; inspect the actual coalition answers and supporting quotes.",
    "Generation at temperature zero is not guaranteed deterministic. Each coalition is cached within this explanation; repeated runs can differ.",
    "SHAP is exact for this measured finite game. LIME is an approximation; inspect its local fit and residual.",
]


class AttributionError(RuntimeError):
    def __init__(self, message, usage=None, calls=0):
        super().__init__(message)
        self.usage = usage or {}
        self.calls = calls


def semantic_retention(reference, answers):
    if not answers:
        return []
    vectors = np.asarray(embed_texts([reference] + answers), dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    denominator = norms[0] * norms[1:]
    scores = np.divide(
        vectors[1:] @ vectors[0],
        denominator,
        out=np.zeros(len(answers)),
        where=denominator > 0,
    )
    return np.clip(scores, 0.0, 1.0).tolist()


def explain_game(scores, feature_names, method="both"):
    n = len(feature_names)
    if not 1 <= n <= MAX_SOURCES or len(set(feature_names)) != n:
        raise ValueError("Explain one to four uniquely identified sources")
    if method not in ("shap", "lime", "both"):
        raise ValueError("Unknown explanation method")
    masks = list(product((0, 1), repeat=n))
    if set(scores) != set(masks) or not all(np.isfinite(v) for v in scores.values()):
        raise ValueError("Every coalition must have a finite measured score")
    full = (1,) * n
    baseline = scores[(0,) * n]
    result = {"baseline": float(baseline), "full_context_score": float(scores[full])}
    if method in ("shap", "both"):
        import shap

        def model(matrix):
            return np.array([scores[tuple(int(v) for v in row)] for row in matrix])

        explainer = shap.ExactExplainer(
            model, np.zeros((1, n)), feature_names=feature_names
        )
        explanation = explainer(np.ones((1, n)), max_evals=2**n, silent=True)
        values = np.asarray(explanation.values[0], dtype=float)
        base = float(np.asarray(explanation.base_values).reshape(-1)[0])
        result["shap"] = {
            "implementation": "shap.ExactExplainer",
            "values": values.tolist(),
            "base_value": base,
            "reconstruction": base + float(values.sum()),
            "additivity_error": abs(base + float(values.sum()) - scores[full]),
        }
    if method in ("lime", "both"):
        from lime.lime_base import LimeBase
        from sklearn.linear_model import Ridge

        # LIME requires the explained instance first in the neighborhood.
        ordered = [full] + [mask for mask in masks if mask != full]
        neighborhood = np.array(ordered, dtype=float)
        labels = np.array([[scores[mask]] for mask in ordered])
        distances = np.sqrt(np.mean((neighborhood - 1.0) ** 2, axis=1))
        width, ridge_alpha = 0.75, 0.01
        lime = LimeBase(
            kernel_fn=lambda d: np.exp(-(d**2) / (width**2)), random_state=17
        )
        intercept, weights, r2, prediction = lime.explain_instance_with_data(
            neighborhood,
            labels,
            distances,
            label=0,
            num_features=n,
            feature_selection="none",
            model_regressor=Ridge(alpha=ridge_alpha, fit_intercept=True),
        )
        values = [0.0] * n
        for index, weight in weights:
            values[index] = float(weight)
        local_prediction = float(np.asarray(prediction).reshape(-1)[0])
        result["lime"] = {
            "implementation": "lime.lime_base.LimeBase",
            "values": values,
            "intercept": float(intercept),
            "weighted_r_squared": float(r2),
            "local_prediction": local_prediction,
            "full_context_residual": float(scores[full] - local_prediction),
            "kernel": "exp(-normalized_hamming_distance / kernel_width**2)",
            "kernel_width": width,
            "ridge_alpha": ridge_alpha,
            "seed": 17,
        }
    return result


def explain_sources(
    question,
    response,
    generator,
    method="both",
    score_answers=None,
    deadline_seconds=90,
):
    sources = response.get("top_chunks", [])
    n = len(sources)
    if response.get("refused") or response.get("generation_mode") != "groq":
        raise ValueError("Explain a successful LLM answer")
    ids = [s["id"] for s in sources]
    if not 1 <= n <= MAX_SOURCES or len(set(ids)) != n:
        raise ValueError("Explain one to four uniquely identified sources")
    if method not in ("shap", "lime", "both"):
        raise ValueError("Unknown explanation method")
    start = time.perf_counter()
    masks = list(product((0, 1), repeat=n))
    full, empty = (1,) * n, (0,) * n
    reference = " ".join(c["text"] for c in response["citations"])
    if not reference.strip():
        raise ValueError("The reference answer has no validated claims")
    rows = {
        empty: {
            "mask": list(empty),
            "source_ids": [],
            "answer": None,
            "outcome": "empty_context_refusal",
            "score": 0.0,
        },
        full: {
            "mask": list(full),
            "source_ids": ids,
            "answer": reference,
            "outcome": "original_answer_reused",
            "score": 1.0,
        },
    }
    calls, usage = 0, {}
    try:
        for mask in masks:
            if mask in rows:
                continue
            if time.perf_counter() - start > deadline_seconds:
                raise AttributionError(
                    "Explanation time budget exhausted; no partial attribution was published",
                    usage,
                    calls,
                )
            subset = [source for present, source in zip(mask, sources) if present]
            calls += 1
            claims, used = generator(question, subset)
            for key, value in used.items():
                usage[key] = usage.get(key, 0) + value
            accepted, rejected = validate_claims(claims, subset)
            text = " ".join(c["text"] for c in accepted) if not rejected else None
            rows[mask] = {
                "mask": list(mask),
                "source_ids": [s["id"] for s in subset],
                "answer": text or None,
                "outcome": "evidence_gate_rejected"
                if rejected
                else "answered"
                if text
                else "model_refused",
                "rejection_reasons": rejected,
                "citations": accepted if not rejected else [],
                "score": 0.0,
            }
        answered = [
            mask for mask in masks if mask not in (empty, full) and rows[mask]["answer"]
        ]
        scores = (score_answers or semantic_retention)(
            reference, [rows[mask]["answer"] for mask in answered]
        )
        if len(scores) != len(answered) or not all(
            np.isfinite(s) and 0 <= s <= 1 for s in scores
        ):
            raise AttributionError(
                "Semantic scorer returned invalid scores", usage, calls
            )
        for mask, score in zip(answered, scores):
            rows[mask]["score"] = float(score)
        explained = explain_game({m: rows[m]["score"] for m in masks}, ids, method)
    except ProviderError as exc:
        raise AttributionError(
            "A coalition LLM request failed; no partial attribution was published",
            usage,
            calls,
        ) from exc
    except AttributionError:
        raise
    except Exception as exc:
        raise AttributionError(
            "Attribution calculation failed; no partial attribution was published",
            usage,
            calls,
        ) from exc
    attributed = []
    for i, source in enumerate(sources):
        item = {
            "source_id": source["id"],
            "source": source["source"],
            "page": source["metadata"].get("page"),
            "text": source["text"],
            "retrieval_similarity": source["similarity"],
        }
        for name in ("shap", "lime"):
            if name in explained:
                item[name + "_value"] = explained[name]["values"][i]
        attributed.append(item)
    return {
        "method": method,
        "target": "validated_answer_semantic_retention",
        "score_definition": "max(0, cosine(embedding(original validated answer), embedding(validated coalition answer))); refusal/rejected answer=0; original full-context answer=1",
        "baseline_definition": "empty context -> application refusal -> 0",
        "reference_answer": reference,
        "feature_definition": "one binary presence/absence feature per retrieved passage; retained passages preserve original order",
        "embedding_model": __import__("backend.config", fromlist=["MODEL"]).MODEL,
        "generation_model": __import__("os").getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        "coalition_count": len(rows),
        "additional_generation_calls": calls,
        "usage": usage,
        "duration_ms": round((time.perf_counter() - start) * 1000, 2),
        "sources": attributed,
        "coalitions": [rows[m] for m in masks],
        "limitations": LIMITATIONS,
        **explained,
    }
