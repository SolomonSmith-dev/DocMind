"""Document metadata store, kept in SQLite (docmind.db, the file that holds users).

Holds ingested documents and their chunks for listing. The vectors live in
ChromaDB. Documents survive a restart (ticket 53). A store reads and writes
the file on every call, so a second process on the same file sees the same
documents.
"""

import json
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from docmind.core.db import PathSource, connect, resolve
from docmind.core.ingest import Chunk, IngestedDocument


@dataclass
class DocumentRecord:
    """Metadata record for an uploaded document."""

    doc_id: str
    filename: str
    total_pages: int
    chunk_count: int
    uploaded_at: str  # ISO format
    owner_id: str = ""


_COLUMNS = "doc_id, filename, total_pages, chunk_count, uploaded_at, owner_id"


class DocumentStore:
    """Document metadata and chunks in the shared SQLite file."""

    def __init__(self, source: PathSource | None = None) -> None:
        self._source = source

    def bind(self, source: PathSource) -> None:
        """Point the store at a file, or at a function that names it."""
        self._source = source

    def _path(self) -> Path:
        if self._source is None:
            raise RuntimeError("DocumentStore is not bound to a database file")
        return resolve(self._source)

    def save(self, doc: IngestedDocument, owner_id: str = "") -> DocumentRecord:
        record = DocumentRecord(
            doc_id=doc.doc_id,
            filename=doc.filename,
            total_pages=doc.total_pages,
            chunk_count=doc.chunk_count,
            uploaded_at=datetime.now(UTC).isoformat(),
            owner_id=owner_id,
        )
        chunks = json.dumps([asdict(c) for c in doc.chunks])
        with closing(connect(self._path())) as db, db:
            # Upsert keeps the row's place, as a dict key kept its place.
            db.execute(
                f"INSERT INTO documents ({_COLUMNS}, ingested_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET "
                "filename=excluded.filename, total_pages=excluded.total_pages, "
                "chunk_count=excluded.chunk_count, uploaded_at=excluded.uploaded_at, "
                "owner_id=excluded.owner_id, ingested_json=excluded.ingested_json",
                (*asdict(record).values(), chunks),
            )
        return record

    def _select(self, where: str = "", args: tuple = ()) -> list[DocumentRecord]:
        with closing(connect(self._path())) as db:
            rows = db.execute(
                f"SELECT {_COLUMNS} FROM documents {where} ORDER BY rowid", args
            ).fetchall()
        return [DocumentRecord(*row) for row in rows]

    def get(self, doc_id: str) -> DocumentRecord | None:
        found = self._select("WHERE doc_id = ?", (doc_id,))
        return found[0] if found else None

    def get_ingested(self, doc_id: str) -> IngestedDocument | None:
        with closing(connect(self._path())) as db:
            row = db.execute(
                "SELECT doc_id, filename, total_pages, ingested_json "
                "FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        doc_id, filename, total_pages, chunks = row
        return IngestedDocument(
            doc_id=doc_id,
            filename=filename,
            total_pages=total_pages,
            chunks=[Chunk(**c) for c in json.loads(chunks)],
        )

    def list_all(self) -> list[DocumentRecord]:
        return self._select()

    def list_for_owner(self, owner_id: str) -> list[DocumentRecord]:
        return self._select("WHERE owner_id = ?", (owner_id,))

    def reset(self) -> None:
        """Forget every document. The file is left alone when it does not exist."""
        path = self._path()
        if not path.exists():
            return
        with closing(connect(path)) as db, db:
            db.execute("DELETE FROM documents")


# Singleton: create_app() binds it to the SQLite file of the app's settings.
document_store = DocumentStore()
