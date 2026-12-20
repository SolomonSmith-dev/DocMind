"""OIDC fixtures for field tests. `field/tests/conftest.py` registers them;
test modules use them by name and import only the helpers."""

from collections.abc import Iterator
from pathlib import Path

import chromadb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docmind.api import ask as ask_router
from docmind.api import auth as auth_router
from docmind.api import upload as upload_router
from docmind.app import create_app
from docmind.core.retrieval import reset_client, set_client
from docmind.core.session import session_store
from docmind.core.store import document_store
from field.oidc_test_harness import LocalOidcHarness


def prepare_test_app(app: FastAPI, tmp_path: Path) -> FastAPI:
    """Same isolation as tests/conftest.py: temp uploads, ephemeral Chroma,
    no rate limits, empty stores."""
    app.state.settings.upload_dir = str(tmp_path / "uploads")
    app.state.settings.chroma_host = "localhost"
    app.state.settings.chroma_port = 0
    app.state.settings.upload_rate_limit = "10000/minute"
    app.state.settings.ask_rate_limit = "10000/minute"
    document_store._documents = {}
    document_store._ingested = {}
    reset_client()
    ask_router.limiter._storage.reset()
    auth_router.limiter._storage.reset()
    upload_router.limiter._storage.reset()
    session_store._sessions = {}
    return app


@pytest.fixture
def rsa_oidc_keypair() -> LocalOidcHarness:
    """A fresh harness: one RSA key, RS256 signer for the 3 users."""
    return LocalOidcHarness()


@pytest.fixture
def mock_jwks_server(rsa_oidc_keypair: LocalOidcHarness) -> Iterator[LocalOidcHarness]:
    """The harness with every JWKS fetch served locally."""
    with rsa_oidc_keypair.patched_jwks():
        yield rsa_oidc_keypair


@pytest.fixture
def field_test_client(
    mock_jwks_server: LocalOidcHarness,
    _field_chroma_client: chromadb.ClientAPI,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[TestClient]:
    """A field-mode TestClient wired to the harness. No default auth header.

    Chroma is the injected in-process client (field mode never falls back
    to in-memory on its own). Limiters and sessions start empty. Request
    `field_chroma_collection` too for the ingested seed-42 data.
    """
    for name, value in mock_jwks_server.env().items():
        monkeypatch.setenv(name, value)
    app = prepare_test_app(create_app(), tmp_path)
    set_client(_field_chroma_client)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        reset_client()
