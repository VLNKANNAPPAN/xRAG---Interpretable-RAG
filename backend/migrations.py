"""Transactional, additive SQLite migrations. Legacy extracted pages are not invented."""

SCHEMA_VERSION = 3


def migrate(db):
    current = db.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise RuntimeError("Database was created by a newer xRAG version")
    if current < 1:
        for sql in (
            "CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, filename TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id), position INTEGER NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL)",
            "INSERT OR IGNORE INTO state VALUES(1,0)",
        ):
            db.execute(sql)
        db.execute("PRAGMA user_version=1")
    if current < 2:
        db.execute(
            "ALTER TABLE documents ADD COLUMN version_metadata TEXT NOT NULL DEFAULT '{}'"
        )
        db.execute(
            "CREATE TABLE pages(doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, page INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY(doc_id,page))"
        )
        db.execute(
            "CREATE TABLE vector_cache(fingerprint TEXT NOT NULL, digest TEXT NOT NULL, dimension INTEGER NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(fingerprint,digest))"
        )
        db.execute("PRAGMA user_version=2")
    if current < 3:
        db.execute(
            "CREATE TABLE answers(id TEXT PRIMARY KEY, snapshot_id TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, revision INTEGER NOT NULL, answer TEXT NOT NULL, snapshot TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE explanation_jobs(id TEXT PRIMARY KEY, answer_id TEXT NOT NULL REFERENCES answers(id) ON DELETE CASCADE, state TEXT NOT NULL, created_at TEXT NOT NULL, request TEXT NOT NULL, result TEXT, error TEXT)"
        )
        db.execute("PRAGMA user_version=3")
    try:
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(id UNINDEXED, text, tokenize='unicode61')"
        )
    except Exception as exc:
        if "no such module: fts5" not in str(exc).lower():
            raise
        return False
    db.execute(
        "INSERT INTO chunk_fts(id,text) SELECT id,text FROM chunks WHERE id NOT IN (SELECT id FROM chunk_fts)"
    )
    return True
