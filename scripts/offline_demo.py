"""Explicit fixture-only UI demo, isolated from the user's workspace and model provider.

python -m uvicorn scripts.offline_demo:create_demo --factory --port 8765
"""

import hashlib
import os
import re
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from backend.contracts import Draft, EvidenceSpan, Verification
from backend.generation.generator import ProviderError
from backend.main import create_app
from backend.store import Store


class DemoTokenizer:
    model_max_length = 128

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(
        self, text, add_special_tokens=True, return_offsets_mapping=False, **kwargs
    ):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        result = {
            "input_ids": list(range(len(offsets) + (2 if add_special_tokens else 0)))
        }
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def demo_embeddings(texts):
    result = np.zeros((len(texts), 64), dtype="float32")
    for i, text in enumerate(texts):
        for word in re.findall(r"\w+", text.casefold()):
            result[i, int(hashlib.sha256(word.encode()).hexdigest(), 16) % 64] += 1
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-9)


class DemoVerifier:
    identity, version = "offline-demo-fixture", "1"

    def verify(self, claim, sources, alternatives=(), filters=None):
        conflicts = []
        status = "supported"
        if "unambiguous" in claim.text.casefold():
            status = "contradicted"
            conflicts = [
                EvidenceSpan(
                    passage_id=s["id"],
                    start=0,
                    end=len(s["text"]),
                    quote=s["text"],
                    role="contradiction",
                )
                for s in alternatives
                if "20 days" in s["text"]
            ]
        return Verification(
            status=status,
            reason="Offline demonstration fixture verdict; no live semantic model was run",
            relevant_spans=(*claim.evidence, *conflicts),
            verifier_id=self.identity,
            verifier_version=self.version,
        ), {"fixture_verifier_calls": 1}


def demo_draft(question, sources, requested=()):
    q = question.casefold()
    if "outage" in q:
        raise ProviderError("Demonstration provider outage")
    facets = requested or (
        ("annual leave", "salary") if "salary" in q else ("annual leave",)
    )
    if "unsupported" in q or q.strip() == "salary":
        return Draft(requested_facets=facets, claims=()), {
            "fixture_generation_calls": 1
        }
    policy = next(
        (s for s in sources if "Employees receive 18 days" in s["text"]), None
    )
    if policy is None:
        return Draft(requested_facets=facets, claims=()), {
            "fixture_generation_calls": 1
        }
    text = "Employees receive 18 days of annual leave."
    if "negation" in q:
        text = "Employees do not receive 18 days of annual leave."
    elif "conflict" in q:
        text = "The unambiguous allowance is 18 days of annual leave."
    return Draft.model_validate(
        {
            "requested_facets": facets,
            "claims": [
                {
                    "text": text,
                    "facet": facets[0],
                    "type": "direct",
                    "evidence": [
                        {
                            "source_id": policy["id"],
                            "quote": "Employees receive 18 days of annual leave.",
                        }
                    ],
                }
            ],
        }
    ), {"fixture_generation_calls": 1}


demo_draft.model_id = "offline-demo-fixture"
demo_draft.provider = "fixture"


def create_demo():
    os.environ["XRAG_DEMO_FIXTURE"] = "1"
    os.environ["XRAG_API_KEY"] = "demo-workspace-key"
    import backend.embeddings.embedder as embedder_module
    import backend.explainability.coalitions as coalition_module
    import backend.store as store_module

    store_module.embed_texts = demo_embeddings
    store_module.embedding_fingerprint = lambda: "offline-demo-fixture"
    store_module.tokenizer_config = lambda: (
        DemoTokenizer(),
        128,
        "offline-demo-fixture",
    )
    coalition_module.embed_texts = demo_embeddings
    embedder_module.embed_texts = demo_embeddings
    embedder_module.embedding_fingerprint = lambda: "offline-demo-fixture"
    legacy_generator = lambda *_: ([], {"fixture_generation_calls": 1})
    if configured := os.getenv("XRAG_DEMO_DATA_DIR"):
        database = Path(configured).resolve() / "corpus.sqlite3"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            fingerprints = {
                r[0]
                for r in db.execute("SELECT DISTINCT fingerprint FROM vector_cache")
            }
        if fingerprints != {"offline-demo-fixture"}:
            raise ValueError("Only existing offline fixture stores can be resumed")
        return create_app(
            Store(configured),
            legacy_generator,
            draft_generator=demo_draft,
            verifier=DemoVerifier(),
        )
    directory = tempfile.TemporaryDirectory(prefix="xrag-offline-demo-")
    store = Store(directory.name)
    for filename, text in (
        ("policy.txt", "📄 Policy excerpt. Employees receive 18 days of annual leave."),
        (
            "overlapping-policy.txt",
            "An overlapping policy grants employees 20 days of annual leave. No precedence is specified.",
        ),
    ):
        item = store.prepare_document(
            filename,
            [{"page": 1, "text": text}],
            hashlib.sha256(text.encode()).hexdigest(),
        )
        store.add_documents([item])
    app = create_app(
        store, legacy_generator, draft_generator=demo_draft, verifier=DemoVerifier()
    )
    app.state.demo_directory = directory
    return app
