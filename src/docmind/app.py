from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from docmind.api import ask, auth, health, query, upload
from docmind.config import Settings, check_boot_secrets
from docmind.core.retrieval import get_collection_metadata
from docmind.core.session import session_store
from docmind.core.store import document_store
from docmind.logging import setup_logging
from docmind.middleware import RequestIDMiddleware
from docmind.users import users_db_path


def _rate_limit_handler(request: Request, exc: Exception) -> Response:
    """slowapi's handler, typed for Starlette (it takes a RateLimitExceeded)."""
    assert isinstance(exc, RateLimitExceeded)
    return _rate_limit_exceeded_handler(request, exc)


def create_app() -> FastAPI:
    settings = Settings()
    check_boot_secrets(settings)
    if settings.model_backend == "anthropic":
        # Document text would leave this machine. Refuse to boot unless the
        # corpus is proven synthetic, in field mode or not.
        # Lazy: the Ollama backend never loads the field package.
        from field.model_guard import assert_synthetic_corpus_allowed

        assert_synthetic_corpus_allowed(
            Path(settings.corpus_manifest_path),
            get_collection_metadata(
                name=settings.chroma_collection,
                host=settings.chroma_host,
                port=settings.chroma_port,
                field_mode=settings.field_mode,
                persist_dir=settings.chroma_persist_dir if settings.field_mode else "",
            ),
        )
    setup_logging(debug=settings.debug)

    # Rate limiter — keyed by client IP
    limiter = Limiter(key_func=get_remote_address)

    app = FastAPI(title=settings.app_name, version="0.1.0")
    app.state.settings = settings
    app.state.limiter = limiter

    # Documents and sessions share the users' SQLite file. The path is read
    # from the live settings on each call, and a new app starts with no cache.
    def db_path() -> Path:
        return users_db_path(app.state.settings.upload_dir)

    document_store.bind(db_path)
    session_store.bind(db_path)

    # Exception handler for rate limit exceeded
    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)

    # CORS -- explicit origins, no wildcard
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.add_middleware(RequestIDMiddleware)

    app.include_router(health.router, tags=["health"])
    app.include_router(auth.router, prefix="/api", tags=["auth"])
    # Field mode ingests only through the field-ingest CLI, so upload and
    # the per-owner document list are not mounted at all (404). The same with
    # the Anthropic backend: an uploaded file is not proven synthetic.
    if not settings.field_mode and settings.model_backend != "anthropic":
        app.include_router(upload.router, prefix="/api", tags=["upload"])
    app.include_router(query.router, prefix="/api", tags=["query"])
    app.include_router(ask.router, prefix="/api", tags=["ask"])
    if settings.field_mode:
        # Lazy: an install without field mode never loads field.api.
        from field import api as field_api

        app.include_router(field_api.router, prefix="/api", tags=["field"])

    return app


app = create_app()
