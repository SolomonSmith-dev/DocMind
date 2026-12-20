"""ChromaDB vector storage and retrieval.

ChromaDB is our vector database. It stores document chunks alongside
their embedding vectors, then lets us find the most similar chunks
to a user's question using cosine similarity.

The flow:
1. Upload: chunks + embeddings → ChromaDB collection
2. Query: embed the question → find top-k similar chunks → return with scores

We use ChromaDB in client/server mode (separate Docker container) in
production, but fall back to in-process ephemeral mode for testing.
"""

from dataclasses import dataclass

import chromadb
import structlog

from docmind.core.embedding import generate_embeddings
from docmind.core.ingest import Chunk

logger = structlog.get_logger()


class ChromaUnavailableError(RuntimeError):
    """Field mode cannot reach ChromaDB. It never falls back to in-memory."""


# Module-level client — initialized once per (host, port, persist_dir, field_mode)
_client: chromadb.ClientAPI | None = None
_client_key: tuple[str, int, str, bool] | None = None
_injected_client: bool = False


def set_client(client: chromadb.ClientAPI | None) -> None:
    """Use `client` for every call until reset_client(). For in-process tests."""
    global _client, _client_key, _injected_client
    _client, _client_key, _injected_client = client, None, client is not None


def get_client(
    host: str = "localhost",
    port: int = 8000,
    field_mode: bool = False,
    persist_dir: str = "",
) -> chromadb.ClientAPI:
    """Get or create the ChromaDB client.

    With `persist_dir`, opens a local on-disk store. Otherwise connects to
    the ChromaDB service. If that fails, non-field mode falls back to
    ephemeral (in-memory), which is also what tests use; field mode raises
    ChromaUnavailableError.
    """
    global _client, _client_key
    key = (host, port, persist_dir, field_mode)
    if _client is not None and (_injected_client or _client_key == key):
        return _client
    _client = _client_key = None
    if persist_dir:
        client = chromadb.PersistentClient(path=persist_dir)
    else:
        try:
            client = chromadb.HttpClient(host=host, port=port)
            client.heartbeat()  # verify connection
            logger.info("chromadb_connected", host=host, port=port)
        except Exception as exc:
            if field_mode:
                raise ChromaUnavailableError(
                    f"ChromaDB is not reachable at {host}:{port}"
                ) from exc
            logger.warning(
                "chromadb_http_failed_using_ephemeral",
                host=host,
                port=port,
            )
            client = chromadb.EphemeralClient()
    _client, _client_key = client, key
    return _client


def reset_client() -> None:
    """Reset the client. Used in tests to ensure isolation."""
    set_client(None)


def get_collection(
    name: str = "docmind",
    host: str = "localhost",
    port: int = 8000,
    metadata: dict | None = None,
    field_mode: bool = False,
    persist_dir: str = "",
) -> chromadb.Collection:
    """Get or create a ChromaDB collection.

    Chroma uses the metadata only when it creates the collection.
    """
    client = get_client(
        host=host, port=port, field_mode=field_mode, persist_dir=persist_dir
    )
    return client.get_or_create_collection(
        name=name,
        metadata={**(metadata or {}), "hnsw:space": "cosine"},
    )


def set_collection_metadata(
    metadata: dict[str, object],
    name: str = "docmind",
    host: str = "localhost",
    port: int = 8000,
    field_mode: bool = False,
    persist_dir: str = "",
) -> None:
    """Replace the collection's metadata.

    `hnsw:*` keys are dropped: Chroma refuses to change them after creation
    (the distance function stays in the collection's configuration).
    """
    collection = get_collection(
        name, host, port, field_mode=field_mode, persist_dir=persist_dir
    )
    collection.modify(
        metadata={k: v for k, v in metadata.items() if not k.startswith("hnsw:")}
    )


def store_chunks(
    chunks: list[Chunk],
    collection_name: str = "docmind",
    host: str = "localhost",
    port: int = 8000,
    user_id: str | None = None,
    extra_metadatas: list[dict[str, object]] | None = None,
    collection_metadata: dict[str, object] | None = None,
    field_mode: bool = False,
    persist_dir: str = "",
) -> int:
    """Generate embeddings for chunks and store them in ChromaDB.

    Each chunk is stored with:
    - id: unique identifier (doc_id + chunk_index)
    - embedding: dense vector from sentence-transformers
    - document: the chunk text
    - metadata: doc_id, page_number, page_label, source_filename, chunk_index,
      user_id, plus that chunk's entry in `extra_metadatas` (it cannot
      replace those 6)

    user_id is stored in metadata to enable per-user filtering at query time.
    """
    if not chunks:
        return 0

    collection = get_collection(
        collection_name, host, port, field_mode=field_mode, persist_dir=persist_dir
    )

    texts = [c.text for c in chunks]
    embeddings = generate_embeddings(texts)

    ids = [f"{c.doc_id}_{c.chunk_index}" for c in chunks]
    metadatas = [
        {
            "doc_id": c.doc_id,
            "page_number": c.page_number,
            # Chroma metadata has no null, so "no label" is stored as "".
            "page_label": c.page_label or "",
            "chunk_index": c.chunk_index,
            "source_filename": c.source_filename,
            "user_id": user_id or "",
        }
        for c in chunks
    ]
    if extra_metadatas is not None:
        metadatas = [
            {**extra, **base}
            for base, extra in zip(metadatas, extra_metadatas, strict=True)
        ]

    # Field ids come from the file content, and add() silently keeps the old
    # row for an id it already has. A second ingest must replace it.
    write = collection.upsert if field_mode else collection.add
    write(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    if collection_metadata is not None:
        set_collection_metadata(
            collection_metadata, collection_name, host, port, field_mode, persist_dir
        )

    logger.info(
        "chunks_stored",
        collection=collection_name,
        count=len(chunks),
        doc_id=chunks[0].doc_id,
        user_id=user_id,
    )

    return len(chunks)


@dataclass
class RetrievalResult:
    """A single retrieved chunk with its similarity score."""

    text: str
    page_number: int
    score: float
    doc_id: str
    source_filename: str
    chunk_index: int
    page_label: str | None = None


def retrieve_chunks(
    query: str,
    collection_name: str = "docmind",
    top_k: int = 5,
    doc_id: str | None = None,
    host: str = "localhost",
    port: int = 8000,
    user_id: str | None = None,
    field_mode: bool = False,
    persist_dir: str = "",
) -> list[RetrievalResult]:
    """Find the top-k most relevant chunks for a query.

    Embeds the query text, then searches ChromaDB using cosine similarity.
    Optionally filters by doc_id and/or user_id to scope retrieval.

    Returns results sorted by relevance (highest score first).
    """
    collection = get_collection(
        collection_name, host, port, field_mode=field_mode, persist_dir=persist_dir
    )

    query_embedding = generate_embeddings([query])

    # Build the ChromaDB $and filter from whichever fields are set.
    filters: list[dict] = []
    if doc_id:
        filters.append({"doc_id": doc_id})
    if user_id:
        filters.append({"user_id": user_id})

    if len(filters) == 0:
        where_filter = None
    elif len(filters) == 1:
        where_filter = filters[0]
    else:
        where_filter = {"$and": filters}

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    if results["documents"] and results["documents"][0]:
        for i, text in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            # ChromaDB returns distances; for cosine, similarity = 1 - distance
            distance = results["distances"][0][i]
            score = round(1.0 - distance, 4)

            retrieved.append(
                RetrievalResult(
                    text=text,
                    page_number=meta["page_number"],
                    score=score,
                    doc_id=meta["doc_id"],
                    source_filename=meta["source_filename"],
                    chunk_index=meta["chunk_index"],
                    # .get: chunks stored before this key existed have none.
                    page_label=meta.get("page_label") or None,
                )
            )

    logger.info(
        "chunks_retrieved",
        query_length=len(query),
        results=len(retrieved),
        top_score=retrieved[0].score if retrieved else None,
    )

    return retrieved
