"""Publication is a deterministic projection of assessed claims and unmet facets."""


def publication_policy(assessed, facets, declared_unmet=()):
    published = [c for c in assessed if c.verification.status == "supported"]
    withheld = [c for c in assessed if c.verification.status != "supported"]
    covered = {c.claim.requested_question_facet for c in published}
    unmet = list(
        dict.fromkeys(
            [
                *declared_unmet,
                *(f for f in facets if f not in covered),
                *(c.claim.requested_question_facet for c in withheld),
            ]
        )
    )
    unavailable = any(
        c.verification.status == "verification_unavailable" for c in withheld
    )
    if published:
        status = "partial" if unmet else "answered"
    else:
        status = "failed" if unavailable else "abstained"
    return {
        "published_claims": published,
        "withheld_claims": withheld,
        "status": status,
        "unmet_facets": unmet,
        "failure_reason": "Semantic verification was unavailable"
        if status == "failed"
        else None,
        "published_text": " ".join(
            f"{c.claim.text} [{i + 1}]" for i, c in enumerate(published)
        )
        or None,
    }
