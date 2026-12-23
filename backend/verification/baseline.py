"""Historical quote/number gate, preserved for the component-A baseline.

Whitespace/case normalization is legacy behavior. It is not exact character-span
alignment and passing this gate must never be called semantic verification.
"""

import re


def normalize(text):
    return " ".join(text.split()).casefold()


def validate_claims(claims, sources):
    by_id = {s["id"]: s for s in sources}
    accepted, rejected = [], []
    for claim in claims:
        if not isinstance(claim, dict) or any(
            not isinstance(claim.get(k), str) or not claim[k].strip()
            for k in ("text", "source_id", "quote")
        ):
            rejected.append("Malformed claim")
            continue
        source = by_id.get(claim["source_id"])
        if source is None or normalize(claim["quote"]) not in normalize(source["text"]):
            rejected.append("Unknown source or evidence quote absent from source")
            continue
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim["text"]))
        quote_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim["quote"]))
        if not numbers <= quote_numbers:
            rejected.append("Claim contains a number absent from its quoted evidence")
            continue
        accepted.append(
            {
                **claim,
                "source": source["source"],
                "page": source["metadata"].get("page"),
            }
        )
    return accepted, rejected
