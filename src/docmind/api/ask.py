import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from docmind.core.auth import Principal, get_current_principal
from docmind.core.chat import LLMUnavailableError, generate_answer
from docmind.core.cited_pages import cited_pages
from docmind.core.rerank import rerank
from docmind.core.retrieval import (
    ChromaUnavailableError,
    get_collection_metadata,
    retrieve_chunks,
)
from docmind.core.session import session_store

router = APIRouter()
logger = structlog.get_logger()
limiter = Limiter(key_func=get_remote_address)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None


class SourceInfo(BaseModel):
    """A chunk the search returned: the evidence the model was given."""

    page_number: int
    source_filename: str
    text_snippet: str
    page_label: str | None = None


class CitedPage(BaseModel):
    """A page the answer text names. The file name is "" when no Source has it."""

    page_number: int
    source_filename: str


class AskResponse(BaseModel):
    answer: str
    # What the search returned, best rank first (ADR-0001).
    sources: list[SourceInfo]
    # What the answer says it used, read from the answer text.
    citations: list[CitedPage]
    model: str
    chunks_used: int
    # Weighted confidence in [0, 1].
    # Factors: top similarity (0.5) + coverage (0.3) + LLM self-report (0.2).
    confidence: float
    # True when confidence falls below DOCMIND_LOW_CONFIDENCE_THRESHOLD.
    low_confidence: bool
    session_id: str | None = None
    # Field mode: True for every refusal, whatever its cause.
    refused: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None


def _count_or_none(value: object) -> int | None:
    """A token count, or None for anything else (a test double, no count)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@router.post("/ask", response_model=AskResponse)
@limiter.limit("30/minute")
def ask_question(
    request: Request,
    body: AskRequest,
    principal: Principal = Depends(get_current_principal),
):
    """Ask a question about uploaded documents.

    Full RAG pipeline:
    1. Retrieve relevant chunks via semantic search
    2. Build prompt with delimiter-wrapped context
    3. Send to Ollama LLM for answer synthesis
    4. Return the answer with its Sources (the chunks searched), its
       citations (the pages the answer text names) and a confidence score

    If Ollama is unavailable, returns retrieved chunks directly
    instead of failing (graceful degradation): Sources, and no citations.
    Field mode never does that:
    it gives HTTP 503. Its refusals all have one fixed shape (`refused`).
    The Anthropic backend also gives HTTP 503 when the corpus is not proven
    synthetic, in both modes.

    A sync def: FastAPI runs the blocking embedding, Chroma and LLM calls in
    its threadpool, so they never stall the event loop.
    """
    settings = request.app.state.settings

    # When re-ranking is enabled, fetch a larger candidate set then narrow it.
    retrieval_k = settings.rerank_candidates if settings.enable_rerank else body.top_k
    # Resolve session -- scoped to the owner to prevent cross-user hijacking.
    # In field mode the owner includes the groups: a group change starts a
    # fresh session, so old answers never reach a user with new access.
    session_owner = (
        f"{principal.sub}|{','.join(sorted(principal.groups))}"
        if settings.field_mode
        else principal.sub
    )
    session = session_store.get_or_create(body.session_id, session_owner)
    prior_turns = session.recent_turns(settings.session_window)

    include_superseded = False
    if settings.field_mode:
        # Lazy: non-field installs never load the field package.
        from field.versioning import wants_historical_version

        include_superseded = wants_historical_version(body.question)

    # The Anthropic backend proves the corpus is synthetic on every call, so it
    # reads the collection metadata. Empty for Ollama: no field package then.
    anthropic_backend = settings.model_backend == "anthropic"
    collection_metadata = None
    guard_errors: tuple[type[Exception], ...] = ()
    if anthropic_backend:
        from field.model_guard import SyntheticCorpusGuardError

        guard_errors = (SyntheticCorpusGuardError,)
    unavailable: tuple[type[Exception], ...] = (LLMUnavailableError, *guard_errors)

    try:
        if anthropic_backend:
            collection_metadata = get_collection_metadata(
                name=settings.chroma_collection,
                host=settings.chroma_host,
                port=settings.chroma_port,
                field_mode=settings.field_mode,
                persist_dir=settings.chroma_persist_dir if settings.field_mode else "",
            )
        chunks = retrieve_chunks(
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
    except PermissionError:
        if not settings.field_mode:
            raise
        # No group means no access. The answer is the uniform refusal.
        chunks = []
    except ChromaUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Document store unavailable"
        ) from exc

    if settings.enable_rerank and chunks:
        chunks = rerank(query=body.question, chunks=chunks, top_k=body.top_k)

    try:
        result = generate_answer(
            question=body.question,
            chunks=chunks,
            ollama_base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            top_k_requested=body.top_k,
            low_confidence_threshold=settings.low_confidence_threshold,
            prior_turns=prior_turns if prior_turns else None,
            field_mode=settings.field_mode,
            refusal_score_threshold=settings.refusal_score_threshold,
            model_backend=settings.model_backend,
            anthropic_model=settings.anthropic_model,
            anthropic_api_key=settings.anthropic_api_key,
            manifest_path=settings.corpus_manifest_path,
            collection_metadata=collection_metadata,
        )
    except unavailable as exc:
        # A failed synthetic-corpus guard is logged. The client sees no cause.
        logger.warning("ask_model_unavailable", error=str(exc))
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Language model unavailable"
        ) from exc

    # Record this turn for future context
    session.add_turn(question=body.question, answer=result.answer)

    logger.info(
        "ask_completed",
        question_length=len(body.question),
        model=result.model,
        chunks_used=result.chunks_used,
        sources=len(result.citations),
        confidence=result.confidence,
        low_confidence=result.low_confidence,
    )

    # A MagicMock result (tests/test_session.py) has no real `refused`.
    refused = result.refused if isinstance(result.refused, bool) else False
    sources = [
        SourceInfo(
            page_number=c.page_number,
            source_filename=c.source_filename,
            text_snippet=c.text_snippet,
            page_label=c.page_label,
        )
        for c in result.citations
    ]
    # The fallback answer lists the chunks, so its "[Page 2, a.pdf]" tags are
    # not the model citing anything. A refusal cites nothing either.
    cited = (
        []
        if refused or result.model == "fallback"
        else cited_pages(
            result.answer, [(s.page_number, s.source_filename) for s in sources]
        )
    )
    return AskResponse(
        answer=result.answer,
        sources=sources,
        citations=[CitedPage(page_number=p, source_filename=f) for p, f in cited],
        model=result.model,
        chunks_used=result.chunks_used,
        confidence=result.confidence,
        low_confidence=result.low_confidence,
        session_id=session.id,
        refused=refused,
        # A refusal never carries token counts.
        input_tokens=None if refused else _count_or_none(result.input_tokens),
        output_tokens=None if refused else _count_or_none(result.output_tokens),
    )
