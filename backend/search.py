"""Bounded retrieval, optional research reranker and diverse context packing."""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        os.getenv("XRAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        revision=os.getenv("XRAG_RERANKER_REVISION") or None,
        local_files_only=os.getenv("XRAG_LOCAL_MODELS_ONLY") == "1",
    )


def retrieve_context(store, question, k, method, filters, rerank=False):
    # Freeze both generation and bounded conflict candidates at the same revision.
    with store.lock:
        candidates = store.search(question, min(max(k * 4, 20), 40), method, filters)
        revision = store.revision
        fingerprint = store.fingerprint
        _, rows = store.snapshot()
        neighbors = {
            (s["doc_id"], s["metadata"]["position"]): s
            for s in rows
            if store.applicable(s, filters)
        }
    if rerank and candidates:
        scores = reranker().predict([(question, s["text"]) for s in candidates])
        candidates = [
            {**s, "metadata": {**s["metadata"], "reranker_score": float(score)}}
            for s, score in sorted(zip(candidates, scores), key=lambda p: -float(p[1]))
        ]
    budget = int(os.getenv("XRAG_CONTEXT_TOKENS", "1800"))
    character_budget = int(os.getenv("XRAG_CONTEXT_CHARACTERS", "16000"))
    chosen, tokens, seen_docs = [], 0, set()
    # One highly ranked passage per document first, then complementary passages.
    ordered = []
    for source in candidates:
        if source["doc_id"] not in seen_docs:
            ordered.append(source)
            seen_docs.add(source["doc_id"])
    ordered += [s for s in candidates if s not in ordered]
    for source in ordered:
        count = source["metadata"].get("token_count", len(source["text"].split()) + 2)
        if len(chosen) >= k:
            break
        if (
            tokens + count <= budget
            and sum(len(s["text"]) for s in chosen) + len(source["text"])
            <= character_budget
        ):
            chosen.append(source)
            tokens += count
    # A neighboring passage can carry a condition split across chunk boundaries.
    if len(chosen) < k:
        for source in list(chosen):
            for offset in (-1, 1):
                neighbor = neighbors.get(
                    (source["doc_id"], source["metadata"]["position"] + offset)
                )
                if not neighbor or any(s["id"] == neighbor["id"] for s in chosen):
                    continue
                count = neighbor["metadata"].get(
                    "token_count", len(neighbor["text"].split()) + 2
                )
                if (
                    len(chosen) < k
                    and tokens + count <= budget
                    and sum(len(s["text"]) for s in chosen) + len(neighbor["text"])
                    <= character_budget
                ):
                    chosen.append({**neighbor, "similarity": source["similarity"]})
                    tokens += count
    chosen_ids = {s["id"] for s in chosen}
    alternatives = []
    for source in candidates:
        if (
            source["id"] not in chosen_ids
            and len(alternatives) < 4
            and sum(len(s["text"]) for s in alternatives) + len(source["text"])
            <= character_budget
        ):
            alternatives.append(source)
    return chosen, alternatives, revision, fingerprint
