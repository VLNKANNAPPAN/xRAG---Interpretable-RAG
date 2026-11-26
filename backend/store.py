"""SQLite is authoritative; FAISS is a disposable in-memory snapshot.
A snapshot is rebuilt from ordered chunk IDs when revision changes. There is no independent
index file that can silently drift from metadata. Single application worker only.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import faiss

from backend.embeddings.embedder import embed_texts


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "corpus.sqlite3"
        self.lock = threading.RLock()
        self.index = None
        self.rows = []
        self.revision = -1
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, filename TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id), position INTEGER NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL);
            INSERT OR IGNORE INTO state VALUES(1, 0);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def documents(self):
        with self.connect() as db:
            return [
                {"id": r[0], "filename": r[1], "num_chunks": r[2]}
                for r in db.execute(
                    "SELECT d.id,d.filename,count(c.id) FROM documents d LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id ORDER BY d.id"
                )
            ]

    def add_documents(self, documents):
        # All documents in one upload commit together or none do.
        with self.lock, self.connect() as db:
            for doc in documents:
                db.execute(
                    "INSERT INTO documents VALUES(?,?)", (doc["id"], doc["filename"])
                )
                for i, (text, meta) in enumerate(zip(doc["chunks"], doc["metadata"])):
                    db.execute(
                        "INSERT INTO chunks VALUES(?,?,?,?,?)",
                        (f"{doc['id']}:{i}", doc["id"], i, text, json.dumps(meta)),
                    )
            db.execute("UPDATE state SET revision=revision+1 WHERE id=1")

    def snapshot(self):
        with self.lock, self.connect() as db:
            revision = db.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]
            if revision != self.revision:
                rows = [
                    {
                        "id": r[0],
                        "doc_id": r[1],
                        "text": r[2],
                        "metadata": json.loads(r[3]),
                        "source": r[4],
                    }
                    for r in db.execute(
                        "SELECT c.id,c.doc_id,c.text,c.metadata,d.filename FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.doc_id,c.position"
                    )
                ]
                index = None
                if rows:
                    embeddings = embed_texts([r["text"] for r in rows])
                    index = faiss.IndexFlatIP(embeddings.shape[1])
                    index.add(embeddings)
                self.index, self.rows, self.revision = index, rows, revision
            return self.index, self.rows

    def search(self, query, k=5):
        if k <= 0:
            raise ValueError("k must be positive")
        # Return row metadata by index position, never by text equality.
        index, rows = self.snapshot()
        if index is None:
            return []
        scores, positions = index.search(embed_texts([query]), min(k, len(rows)))
        return [
            {**rows[int(i)], "similarity": float(s)}
            for s, i in zip(scores[0], positions[0])
            if i >= 0
        ]

    def reset(self):
        with self.lock, self.connect() as db:
            db.execute("DELETE FROM chunks")
            db.execute("DELETE FROM documents")
            db.execute("UPDATE state SET revision=revision+1 WHERE id=1")
