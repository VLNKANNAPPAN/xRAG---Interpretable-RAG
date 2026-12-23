"""Resolve exact quotes against immutable retained passage text; no normalization."""

import hashlib

from backend.contracts import Claim, EvidenceSpan


def resolve_claim(candidate, claim_id, sources):
    by_id = {s["id"]: s for s in sources}
    spans, errors = [], []
    for item in candidate.evidence:
        source = by_id.get(item.source_id)
        if source is None:
            errors.append("Unknown passage ID")
            continue
        meta, text = source["metadata"], source["text"]
        if meta.get("alignment") != "retained_page_text":
            errors.append(
                "Original extracted page text is unavailable; re-upload this legacy document"
            )
            continue
        if meta.get("text_digest") != hashlib.sha256(text.encode()).hexdigest():
            errors.append("Retained passage digest mismatch")
            continue
        start, end = item.start, item.end
        if start is None and end is None:
            start = text.find(item.quote)
            if start < 0 or text.find(item.quote, start + 1) >= 0:
                errors.append(
                    "Quote is absent or ambiguous; exact offsets are required"
                )
                continue
            end = start + len(item.quote)
        if (
            start is None
            or end is None
            or start < 0
            or end <= start
            or text[start:end] != item.quote
            or end > len(text)
        ):
            errors.append("Quote offsets do not align exactly with retained text")
            continue
        spans.append(
            EvidenceSpan(
                passage_id=item.source_id,
                start=start,
                end=end,
                quote=item.quote,
                role=item.role,
            )
        )
    claim = Claim(
        claim_id=claim_id,
        text=candidate.text,
        type=candidate.type,
        evidence=tuple(spans),
        requested_question_facet=candidate.facet,
        calculation=candidate.calculation.model_dump(mode="json")
        if candidate.calculation
        else None,
    )
    return claim, errors
