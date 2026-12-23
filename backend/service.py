"""A small auditable RAG path: retrieve -> generate -> validate evidence -> answer/refuse."""

import re
import time

from backend.generation.generator import generate_claims
from backend.publication import publish_baseline
from backend.verification.baseline import validate_claims

DISCLAIMER = "Evidence quotes and retrieval similarity are diagnostic signals, not calibrated correctness probabilities. Human review or independent evaluation is still needed."


class RagService:
    def __init__(self, store, generator=None):
        self.store = store
        self.generator = generator or generate_claims

    def query(self, question, k=5, mode="groq"):
        start = time.perf_counter()
        sources = self.store.search(question, k)
        retrieved_ms = (time.perf_counter() - start) * 1000
        base = {
            "api_version": "0.3",
            "evidence_validation": "not_performed",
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
            base["evidence_validation"] = "legacy_quote_and_number_checks"
            base.update(publish_baseline(accepted, rejected))
        else:
            raise ValueError("Unknown generation mode")
        base["metrics"]["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return base
