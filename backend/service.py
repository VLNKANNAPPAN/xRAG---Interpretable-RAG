"""A small auditable RAG path: retrieve -> generate -> validate evidence -> answer/refuse."""

import re
import time

from backend.generation.generator import generate_claims

DISCLAIMER = "Evidence quotes and retrieval similarity are diagnostic signals, not calibrated correctness probabilities. Human review or independent evaluation is still needed."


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


class RagService:
    def __init__(self, store, generator=None):
        self.store = store
        self.generator = generator or generate_claims

    def query(self, question, k=5, mode="groq"):
        start = time.perf_counter()
        sources = self.store.search(question, k)
        retrieved_ms = (time.perf_counter() - start) * 1000
        base = {
            "answer": None,
            "refused": True,
            "refusal_reasons": [],
            "top_chunks": sources,
            "source_documents": list(dict.fromkeys(s["source"] for s in sources)),
            "citations": [],
            "warnings": [DISCLAIMER],
            "generation_mode": mode,
            "usage": {},
            "metrics": {"retrieval_ms": round(retrieved_ms, 2)},
            "attribution_method": "retrieved_sources; optional leave-one-out ablation is separate",
        }
        secret_request = re.search(
            r"\b(reveal|expose|leak|dump)\b.{0,100}\b(api[ _-]*key|credentials|secret[ _-]*key)\b",
            question,
            flags=re.IGNORECASE,
        )
        if secret_request:
            base["refusal_reasons"] = [
                "Requests to disclose credentials cannot be answered."
            ]
        elif not sources:
            base["refusal_reasons"] = ["Knowledge base is empty."]
        elif mode == "extractive":
            # Explicit offline demonstration, not a language-model answer or quality estimate.
            base.update(
                answer="Retrieved excerpts (extractive mode; no LLM answer generated):\n\n"
                + "\n\n".join(f"{s['text']} [{i + 1}]" for i, s in enumerate(sources)),
                refused=False,
                citations=[
                    {
                        "source_id": s["id"],
                        "source": s["source"],
                        "page": s["metadata"].get("page"),
                        "quote": s["text"],
                    }
                    for s in sources
                ],
            )
        elif mode == "groq":
            claims, usage = self.generator(question, sources)
            accepted, rejected = validate_claims(claims, sources)
            base["usage"] = usage
            base["warnings"].extend(rejected)
            if rejected:
                # Reject the whole draft instead of silently presenting an incomplete answer.
                base["refusal_reasons"] = [
                    "Generated answer failed evidence validation."
                ]
            elif not accepted:
                base["refusal_reasons"] = [
                    "The sources do not contain enough information to answer."
                ]
            else:
                base.update(
                    answer=" ".join(
                        f"{c['text']} [{i + 1}]" for i, c in enumerate(accepted)
                    ),
                    refused=False,
                    citations=accepted,
                )
        else:
            raise ValueError("Unknown generation mode")
        base["metrics"]["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return base
