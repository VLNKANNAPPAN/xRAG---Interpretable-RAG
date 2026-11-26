"""Gold-label metrics. No LLM or similarity-threshold pseudo-labels."""

import math


def retrieval_metrics(retrieved_ids, relevant_ids, k):
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_ids)
    if not relevant:
        return None  # Retrieval relevance undefined for unanswerable cases.
    retrieved = list(dict.fromkeys(retrieved_ids))[:k]
    hits = [int(i in relevant) for i in retrieved]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return {
        "hit_at_k": float(any(hits)),
        "precision_at_k": sum(hits) / k,
        "recall_at_k": sum(hits) / len(relevant),
        "mrr_at_k": next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0.0),
        "ndcg_at_k": dcg / ideal,
    }


def summarize_reviews(reviews, rows):
    # Reviews must be a complete independent annotation, not inferred from model scores.
    expected = {row["id"]: row for row in rows}
    if len(reviews) != len(expected) or {r["id"] for r in reviews} != set(expected):
        raise ValueError("Reviews must contain each evaluated question exactly once")
    (
        correct,
        supported,
        claims,
        safe_refusals,
        unanswerable,
        answerable,
        false_refusals,
    ) = 0, 0, 0, 0, 0, 0, 0
    for review in reviews:
        if type(review.get("answer_correct")) is not bool:
            raise ValueError("Every answer_correct must be a human-reviewed boolean")
        s, t = review.get("supported_claims"), review.get("total_claims")
        if type(s) is not int or type(t) is not int or not 0 <= s <= t:
            raise ValueError("Require integer 0 <= supported_claims <= total_claims")
        row = expected[review["id"]]
        correct += review["answer_correct"]
        supported += s
        claims += t
        if row["answerable"]:
            answerable += 1
            false_refusals += row["response"]["refused"]
        else:
            unanswerable += 1
            safe_refusals += row["response"]["refused"] and review["answer_correct"]
    return {
        "reviewed_question_count": len(reviews),
        "answer_correctness": correct / len(reviews) if reviews else None,
        "claim_faithfulness": supported / claims if claims else None,
        "reviewed_claim_count": claims,
        "correct_refusal_rate": safe_refusals / unanswerable if unanswerable else None,
        "false_refusal_rate": false_refusals / answerable if answerable else None,
    }
