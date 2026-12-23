import json
import sqlite3

import numpy as np
import pytest

from backend.ingestion.token_chunks import token_chunks
from backend.store import Store
from tests.fakes import Tokenizer


def document(store, text, filename="policy.txt", metadata=None):
    import hashlib

    return store.prepare_document(
        filename,
        [{"page": 1, "text": text}],
        hashlib.sha256(text.encode()).hexdigest(),
        metadata,
    )


class CharacterTokenizer(Tokenizer):
    model_max_length = 14

    def __call__(
        self, text, add_special_tokens=True, return_offsets_mapping=False, **kwargs
    ):
        result = {
            "input_ids": list(range(len(text) + (2 if add_special_tokens else 0)))
        }
        if return_offsets_mapping:
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result


def test_token_dense_text_has_exact_offsets_and_no_truncation():
    text = "id-ABCD_0123456789" * 25 + "\r\n\r\nEnd."
    tokenizer = CharacterTokenizer()
    chunks, metadata = token_chunks(
        [{"text": text, "page": 2}], tokenizer, 14, "fixture", overlap=2
    )
    covered = set()
    for chunk, meta in zip(chunks, metadata):
        assert text[meta["start"] : meta["end"]] == chunk
        assert meta["token_count"] == len(tokenizer(chunk)["input_ids"]) <= 14
        covered.update(range(meta["start"], meta["end"]))
    assert covered == set(range(len(text)))


def test_single_huge_unknown_token_is_bounded_without_losing_text():
    text = "X" * 15000
    chunks, metadata = token_chunks(
        [{"text": text, "page": 1}], Tokenizer(), 128, "fixture"
    )
    assert len(chunks) == 4 and "".join(chunks) == text
    assert all(len(chunk) <= 4000 for chunk in chunks)
    assert all(
        text[m["start"] : m["end"]] == chunk for chunk, m in zip(chunks, metadata)
    )


def test_incremental_embedding_cache_and_restart_mapping(store, monkeypatch):
    original = __import__("backend.store", fromlist=["embed_texts"]).embed_texts
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return original(texts)

    monkeypatch.setattr("backend.store.embed_texts", embed)
    a = document(store, "Annual leave is 18 days.")
    b = document(store, "Audit logs are retained for 365 days.", "audit.txt")
    store.add_documents([a])
    store.add_documents([b])
    store.add_documents([document(store, a["chunks"][0], "duplicate.txt")])
    assert calls == [a["chunks"], b["chunks"]]
    before = [r["id"] for r in store.snapshot()[1]]
    calls.clear()
    restarted = Store(store.directory)
    assert [r["id"] for r in restarted.snapshot()[1]] == before
    assert calls == []
    assert len(set(before)) == 3


def test_failed_ingestion_leaves_old_revision_and_index_usable(store, monkeypatch):
    store.add_documents([document(store, "Existing policy.")])
    old_revision = store.corpus_revision()
    old_index = store.snapshot()[0]

    def fail(texts):
        raise RuntimeError("Embedding outage")

    monkeypatch.setattr("backend.store.embed_texts", fail)
    with pytest.raises(RuntimeError):
        store.add_documents([document(store, "Changed policy.")])
    assert store.corpus_revision() == old_revision
    assert store.snapshot()[0] is old_index
    assert len(store.documents()) == 1
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM vector_cache").fetchone()[0] == 1


def test_bad_vector_batch_cannot_publish(store, monkeypatch):
    monkeypatch.setattr(
        "backend.store.embed_texts",
        lambda texts: np.full((len(texts), 4), float("nan"), dtype="float32"),
    )
    with pytest.raises(ValueError, match="invalid vectors"):
        store.add_documents([document(store, "Policy text.")])
    assert store.documents() == [] and store.corpus_revision() == 0


def test_old_sqlite_is_migrated_without_inventing_pages(store):
    path = store.directory / "legacy"
    path.mkdir()
    with sqlite3.connect(path / "corpus.sqlite3") as db:
        db.executescript(
            "CREATE TABLE documents(id TEXT PRIMARY KEY,filename TEXT NOT NULL); CREATE TABLE chunks(id TEXT PRIMARY KEY,doc_id TEXT,position INTEGER,text TEXT,metadata TEXT); CREATE TABLE state(id INTEGER PRIMARY KEY,revision INTEGER); INSERT INTO state VALUES(1,4); INSERT INTO documents VALUES('legacy','old.txt');"
        )
        db.execute(
            "INSERT INTO chunks VALUES(?,?,?,?,?)",
            ("legacy:0", "legacy", 0, "Old retained chunk", json.dumps({"page": 3})),
        )
    migrated = Store(path)
    assert migrated.page("legacy", 3) is None
    rows = migrated.snapshot()[1]
    assert rows[0]["id"] == "legacy:0" and rows[0]["metadata"]["version"] == {}
    assert migrated.corpus_revision() == 4
    with migrated.connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3


def test_effective_scope_filters_and_page_preservation(store):
    old = document(
        store,
        "Annual leave is 18 days.\r\n",
        metadata={
            "document_id": "leave",
            "effective_from": "2020-01-01",
            "effective_to": "2024-12-31",
            "jurisdiction": "UK",
            "effective_date_provenance": "Manual fixture annotation",
        },
    )
    store.add_documents([old])
    new = document(
        store,
        "Annual leave is 20 days.",
        metadata={
            "document_id": "leave",
            "effective_from": "2025-01-01",
            "jurisdiction": "UK",
            "effective_date_provenance": "Manual fixture annotation",
            "supersedes_version_id": old["id"],
        },
    )
    store.add_documents([new])
    assert store.page(old["id"], 1) == "Annual leave is 18 days.\r\n"
    assert {
        s["doc_id"]
        for s in store.search("Annual leave", filters={"as_of": "2023-01-01"})
    } == {old["id"]}
    assert {
        s["doc_id"]
        for s in store.search("Annual leave", filters={"as_of": "2026-01-01"})
    } == {new["id"]}
    assert store.search("Annual leave", filters={"jurisdiction": "US"}) == []


def test_fts_fusion_is_bounded_and_survives_delete(store):
    a = document(store, "Policy ID ZX-421 grants 18 days.")
    b = document(store, "Unrelated archived record.", "other.txt")
    store.add_documents([a, b])
    results = store.search('ZX-421 " OR *', 1, "hybrid", {"version_id": a["id"]})
    assert len(results) == 1 and results[0]["doc_id"] == a["id"]
    assert store.delete_document(a["id"])
    assert all(s["doc_id"] != a["id"] for s in store.search("ZX-421", 5, "hybrid"))
    assert store.page(a["id"], 1) is None
