import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from docmind.core.auth import Principal, get_current_principal
from docmind.core.rerank import rerank
from docmind.core.retrieval import ChromaUnavailableError, retrieve_chunks

router = APIRouter()
logger = structlog.get_logger()


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    text: str
    page_number: int
    score: float
    document_id: str
    source_filename: str
    page_label: str | None = None


class QueryResponse(BaseModel):
    query: str
    results: list[Source]


@router.post("/query", response_model=QueryResponse)
def query_documents(
    body: QueryRequest,
    request: Request,
    principal: Principal = Depends(get_current_principal),
):
    """Search uploaded documents using semantic similarity.

    Embeds the question, searches ChromaDB for the most relevant
    chunks, and returns them ranked by similarity score with
    page numbers for citation.

    A sync def: FastAPI runs the blocking embedding and Chroma calls in its
    threadpool, so they never stall the event loop.
    """
    settings = request.app.state.settings

    retrieval_k = settings.rerank_candidates if settings.enable_rerank else body.top_k
    include_superseded = False
    if settings.field_mode:
        # Lazy: non-field installs never load the field package.
        from field.versioning import wants_historical_version

        include_superseded = wants_historical_version(body.question)
    try:
        results = retrieve_chunks(
            query=body.question,
            collection_name=settings.chroma_collection,
            top_k=retrieval_k,
            doc_id=body.document_id,
            host=settings.chroma_host,
            port=settings.chroma_port,
            user_id=None if settings.field_mode else principal.sub,
            allowed_groups=principal.groups,
            field_mode=settings.field_mode,
            include_superseded=include_superseded,
            # Upload never uses persist_dir, so non-field mode must not either.
            persist_dir=settings.chroma_persist_dir if settings.field_mode else "",
        )
    except ChromaUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Document store unavailable"
        ) from exc

    if settings.enable_rerank and results:
        results = rerank(query=body.question, chunks=results, top_k=body.top_k)

    sources = [
        Source(
            text=r.text,
            page_number=r.page_number,
            score=r.score,
            document_id=r.doc_id,
            source_filename=r.source_filename,
            page_label=r.page_label,
        )
        for r in results
    ]

    logger.info(
        "query_executed",
        question_length=len(body.question),
        results_returned=len(sources),
    )

    return QueryResponse(query=body.question, results=sources)
