"""The one SQLite file (docmind.db) that holds documents and sessions.

Users live in the same file (docmind.users, ADR-0002). A connection is opened
for each call, so nothing is held between requests. A store gets its path from
a function, so a test or a deployment that changes the upload folder after
start-up still reads and writes the right file.
"""

import os
import sqlite3
from collections.abc import Callable
from pathlib import Path

PathSource = Path | Callable[[], Path]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    total_pages INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    ingested_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS session_turns_by_session ON session_turns (session_id);
"""


def resolve(source: PathSource) -> Path:
    return source() if callable(source) else source


def connect(path: Path) -> sqlite3.Connection:
    """Open the file, make it (private, 0600) when it is new, and add the tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the file private before SQLite does; never widens an existing file.
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    db = sqlite3.connect(path)
    db.executescript(_SCHEMA)
    return db
