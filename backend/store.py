"""SQLite source of truth, persisted vectors and atomically published FAISS revisions."""

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import faiss
import numpy as np

from backend.embeddings.embedder import (
    EmbeddingError,
    embed_texts,
    embedding_fingerprint,
    tokenizer_config,
)
from backend.ingestion.token_chunks import token_chunks
from backend.migrations import migrate


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "corpus.sqlite3"
        self.lock = threading.RLock()
        self.index, self.rows, self.revision, self.fingerprint = None, [], -1, None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.fts_available = migrate(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def corpus_revision(self):
        with self.connect() as db:
            return db.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]

    def prepare_document(self, filename, segments, content_digest, supplied=None):
        version_id = uuid.uuid4().hex
        supplied = supplied or {}
        meta = {
            "document_id": supplied.get("document_id") or version_id,
            "version_id": version_id,
            "content_digest": content_digest,
            "filename": filename,
            "extraction_version": "pypdf-" + version("pypdf")
            if Path(filename).suffix.lower() == ".pdf"
            else "utf8-sig-raw-newlines-v2",
            "imported_at": datetime.now(UTC).isoformat(),
            **supplied,
        }
        meta.update(
            version_id=version_id, filename=filename, content_digest=content_digest
        )
        from backend.contracts import DocumentVersion

        meta = DocumentVersion.model_validate(meta).model_dump(mode="json")
        tokenizer, limit, fingerprint = tokenizer_config()
        chunks, metadata = token_chunks(segments, tokenizer, limit, fingerprint)
        if not chunks:
            raise ValueError("No text chunks")
        return {
            "id": version_id,
            "filename": filename,
            "chunks": chunks,
            "metadata": metadata,
            "segments": segments,
            "version_metadata": meta,
        }

    def documents(self):
        with self.connect() as db:
            return [
                {
                    "id": r[0],
                    "filename": r[1],
                    "num_chunks": r[2],
                    "version": json.loads(r[3]),
                }
                for r in db.execute(
                    "SELECT d.id,d.filename,count(c.id),d.version_metadata FROM documents d LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id ORDER BY d.id"
                )
            ]

    @staticmethod
    def _rows(db):
        return [
            {
                "id": r[0],
                "doc_id": r[1],
                "text": r[2],
                "metadata": {
                    **json.loads(r[3]),
                    "version": json.loads(r[5]),
                    "position": r[6],
                },
                "source": r[4],
            }
            for r in db.execute(
                "SELECT c.id,c.doc_id,c.text,c.metadata,d.filename,d.version_metadata,c.position FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.doc_id,c.position"
            )
        ]

    @staticmethod
    def _index(db, rows, fingerprint):
        if not rows:
            return None
        needed = {digest(r["text"]) for r in rows}
        cached = {}
        for key, dimension, blob in db.execute(
            "SELECT digest,dimension,vector FROM vector_cache WHERE fingerprint=?",
            (fingerprint,),
        ):
            if key not in needed:
                continue
            try:
                vector = np.frombuffer(blob, dtype="float32").copy()
            except ValueError as exc:
                raise EmbeddingError("Persisted vector bytes are invalid") from exc
            if (
                dimension <= 0
                or len(vector) != dimension
                or not np.isfinite(vector).all()
            ):
                raise EmbeddingError("Persisted vector dimension or values are invalid")
            cached[key] = vector
        missing = {
            digest(r["text"]): r["text"]
            for r in rows
            if digest(r["text"]) not in cached
        }
        if missing:
            values = np.asarray(embed_texts(list(missing.values())), dtype="float32")
            if (
                values.ndim != 2
                or values.shape[0] != len(missing)
                or values.shape[1] == 0
                or not np.isfinite(values).all()
            ):
                raise EmbeddingError("Embedder returned invalid vectors")
            for key, value in zip(missing, values):
                cached[key] = value
                db.execute(
                    "INSERT INTO vector_cache VALUES(?,?,?,?)",
                    (fingerprint, key, len(value), value.tobytes()),
                )
        try:
            vectors = np.asarray(
                [cached[digest(r["text"])] for r in rows], dtype="float32"
            )
        except ValueError as exc:
            raise EmbeddingError("Persisted vector dimensions disagree") from exc
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise EmbeddingError("Persisted vectors are invalid")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    def add_documents(self, documents):
        if not documents:
            raise ValueError("No documents")
        fingerprint = embedding_fingerprint()
        with self.lock:
            with self.connect() as db:
                for doc in documents:
                    if not doc["chunks"] or len(doc["chunks"]) != len(doc["metadata"]):
                        raise ValueError("Chunk/metadata cardinality mismatch")
                    version = doc.get("version_metadata", {})
                    supersedes = version.get("supersedes_version_id")
                    if supersedes:
                        previous = db.execute(
                            "SELECT version_metadata FROM documents WHERE id=?",
                            (supersedes,),
                        ).fetchone()
                        if (
                            not previous
                            or (
                                json.loads(previous[0]).get("document_id") or supersedes
                            )
                            != version["document_id"]
                        ):
                            raise ValueError(
                                "Superseded version must belong to the same document"
                            )
                    db.execute(
                        "INSERT INTO documents(id,filename,version_metadata) VALUES(?,?,?)",
                        (doc["id"], doc["filename"], json.dumps(version)),
                    )
                    pages = {s["page"]: s["text"] for s in doc.get("segments", [])}
                    for page, text in pages.items():
                        db.execute(
                            "INSERT INTO pages VALUES(?,?,?)", (doc["id"], page, text)
                        )
                    for i, (text, meta) in enumerate(
                        zip(doc["chunks"], doc["metadata"])
                    ):
                        if (
                            meta.get("alignment") == "retained_page_text"
                            and pages.get(meta.get("page"), "")[
                                meta["start"] : meta["end"]
                            ]
                            != text
                        ):
                            raise ValueError(
                                "Chunk is not aligned with retained extraction"
                            )
                        chunk_id = f"{doc['id']}:{i}"
                        db.execute(
                            "INSERT INTO chunks VALUES(?,?,?,?,?)",
                            (chunk_id, doc["id"], i, text, json.dumps(meta)),
                        )
                        if self.fts_available:
                            db.execute(
                                "INSERT INTO chunk_fts(id,text) VALUES(?,?)",
                                (chunk_id, text),
                            )
                rows = self._rows(db)
                index = self._index(db, rows, fingerprint)
                db.execute("UPDATE state SET revision=revision+1 WHERE id=1")
                revision = db.execute(
                    "SELECT revision FROM state WHERE id=1"
                ).fetchone()[0]
            self.index, self.rows, self.revision, self.fingerprint = (
                index,
                rows,
                revision,
                fingerprint,
            )

    def snapshot(self):
        with self.lock:
            with self.connect() as db:
                if not db.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
                    self.index, self.rows, self.revision, self.fingerprint = (
                        None,
                        [],
                        self.corpus_revision(),
                        None,
                    )
                    return None, []
                fingerprint = embedding_fingerprint()
                revision = db.execute(
                    "SELECT revision FROM state WHERE id=1"
                ).fetchone()[0]
                if revision != self.revision or fingerprint != self.fingerprint:
                    rows = self._rows(db)
                    index = self._index(db, rows, fingerprint)
                else:
                    return self.index, self.rows
            self.index, self.rows, self.revision, self.fingerprint = (
                index,
                rows,
                revision,
                fingerprint,
            )
            return self.index, self.rows

    @staticmethod
    def applicable(row, filters):
        meta = row["metadata"].get("version", {})
        for key in ("document_id", "version_id", "jurisdiction", "scope"):
            if filters.get(key) and meta.get(key) != filters[key]:
                return False
        when = filters.get("as_of")
        return not (
            when
            and (
                not meta.get("effective_from")
                or meta["effective_from"] > when
                or (meta.get("effective_to") and meta["effective_to"] < when)
            )
        )

    def search(self, query, k=5, method="dense", filters=None):
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        if method not in ("dense", "hybrid"):
            raise ValueError("Unknown retrieval method")
        with self.lock:
            index, all_rows = self.snapshot()
            if index is None:
                return []
            rows = [r for r in all_rows if self.applicable(r, filters or {})]
            if not rows:
                return []
            if len(rows) != len(all_rows):
                with self.connect() as db:
                    index = self._index(db, rows, self.fingerprint)
            vector = np.asarray(embed_texts([query]), dtype="float32")
            if vector.shape != (1, index.d) or not np.isfinite(vector).all():
                raise ValueError("Query embedding does not match corpus vectors")
            scores, positions = index.search(vector, min(max(k * 4, 20), len(rows)))
            dense = [
                {**rows[int(i)], "similarity": float(score)}
                for score, i in zip(scores[0], positions[0])
                if i >= 0
            ]
            if method == "dense" or not self.fts_available:
                return dense[:k]
            terms = list(dict.fromkeys(re.findall(r"\w+", query)))[:32]
            if not terms:
                return dense[:k]
            expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
            eligible = {r["id"]: r for r in rows}
            with self.connect() as db:
                lexical = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY bm25(chunk_fts)",
                        (expression,),
                    )
                    if r[0] in eligible
                ][: max(k * 4, 20)]
            fused, dense_by_id = {}, {r["id"]: r for r in dense}
            for ranking in ([r["id"] for r in dense], lexical):
                for rank, key in enumerate(ranking, 1):
                    fused[key] = fused.get(key, 0) + 1 / (60 + rank)
            result = []
            for key in sorted(fused, key=lambda i: (-fused[i], i))[:k]:
                row = dense_by_id.get(key, {**eligible[key], "similarity": 0.0})
                result.append(
                    {
                        **row,
                        "metadata": {
                            **row["metadata"],
                            "rrf_score": fused[key],
                            "retrieval_method": "hybrid",
                        },
                    }
                )
            return result

    def page(self, version_id, page):
        with self.connect() as db:
            row = db.execute(
                "SELECT text FROM pages WHERE doc_id=? AND page=?", (version_id, page)
            ).fetchone()
            return row[0] if row else None

    def delete_document(self, version_id):
        with self.lock, self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM documents WHERE id=?", (version_id,)
            ).fetchone():
                return False
            ids = [
                r[0]
                for r in db.execute(
                    "SELECT id FROM chunks WHERE doc_id=?", (version_id,)
                )
            ]
            if self.fts_available:
                db.executemany("DELETE FROM chunk_fts WHERE id=?", [(i,) for i in ids])
            db.execute("DELETE FROM chunks WHERE doc_id=?", (version_id,))
            db.execute("DELETE FROM documents WHERE id=?", (version_id,))
            for answer_id, snapshot in db.execute(
                "SELECT id,snapshot FROM answers"
            ).fetchall():
                if any(
                    s["doc_id"] == version_id for s in json.loads(snapshot)["sources"]
                ):
                    db.execute("DELETE FROM answers WHERE id=?", (answer_id,))
            retained = {digest(r[0]) for r in db.execute("SELECT text FROM chunks")}
            for (key,) in db.execute(
                "SELECT DISTINCT digest FROM vector_cache"
            ).fetchall():
                if key not in retained:
                    db.execute("DELETE FROM vector_cache WHERE digest=?", (key,))
            db.execute("UPDATE state SET revision=revision+1 WHERE id=1")
            return True

    def reset(self):
        with self.lock, self.connect() as db:
            for table in (
                "explanation_jobs",
                "answers",
                "chunks",
                "pages",
                "documents",
                "vector_cache",
            ):
                db.execute(f"DELETE FROM {table}")
            if self.fts_available:
                db.execute("DELETE FROM chunk_fts")
            db.execute("UPDATE state SET revision=revision+1 WHERE id=1")

    def save_answer(self, answer, snapshot):
        with self.lock, self.connect() as db:
            stored = {r[0] for r in db.execute("SELECT id FROM documents")}
            if any(s["doc_id"] not in stored for s in snapshot["sources"]):
                raise RuntimeError("Corpus changed while answering; retry the question")
            db.execute(
                "INSERT INTO answers VALUES(?,?,?,?,?,?)",
                (
                    answer["answer_id"],
                    snapshot["snapshot_id"],
                    datetime.now(UTC).isoformat(),
                    snapshot["corpus_revision"],
                    json.dumps(answer),
                    json.dumps(snapshot),
                ),
            )

    def answer(self, answer_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT answer,snapshot FROM answers WHERE id=?", (answer_id,)
            ).fetchone()
            return (
                {"answer": json.loads(row[0]), "snapshot": json.loads(row[1])}
                if row
                else None
            )
