"""Baseline publication policy; formatting never introduces new factual text."""


def publish_baseline(accepted, rejected):
    if rejected:
        # Keep the historical all-or-nothing policy until facet-aware verification.
        reasons = ["Generated answer failed evidence validation."]
    elif not accepted:
        reasons = ["The sources do not contain enough information to answer."]
    else:
        return {
            "answer": " ".join(
                f"{c['text']} [{i + 1}]" for i, c in enumerate(accepted)
            ),
            "refused": False,
            "refusal_reasons": [],
            "citations": accepted,
        }
    return {
        "answer": None,
        "refused": True,
        "refusal_reasons": reasons,
        "citations": [],
    }
