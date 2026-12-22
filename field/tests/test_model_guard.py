"""T10: the synthetic-corpus guard and the Anthropic backend.

No test calls a language model or the network. `anthropic` is a fake module.
"""

import hashlib
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from docmind.app import create_app
from docmind.config import Settings
from docmind.core import chat
from docmind.core.chat import LLMUnavailableError, generate_answer
from docmind.core.retrieval import get_collection_metadata
from field.llm_anthropic import MAX_TOKENS
from field.model_guard import SyntheticCorpusGuardError, assert_synthetic_corpus_allowed
from field.tests._ingest_fixtures import FIELD_COLLECTION
from field.tests.test_refusal_and_versions import (
    FIXED,
    PET_V2,
    _body,
    _chunk,
    _fake_ollama,
    _headers,
    _no_ollama,
)

ANSWER = f"A dog costs $45 a month [{PET_V2}, p.2].\nConfidence: 9/10"
ASK = {"question": "What is the monthly pet fee for dogs?"}


def _manifest(
    folder: Path, synthetic: object = True, name: str = "manifest.json"
) -> tuple[Path, dict]:
    """Write a manifest. Return its path and collection metadata that match it."""
    path = folder / name
    path.write_text(json.dumps({"synthetic": synthetic, "files": []}), "utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, {"synthetic": True, "manifest_sha256": digest}


def _fake_anthropic(monkeypatch, reply: str = ANSWER) -> tuple[list, list]:
    """Put a fake `anthropic` module in place. Returns the client arguments
    and the `messages.create` arguments, one entry per call."""
    clients, calls = [], []

    class Messages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                content=[
                    types.SimpleNamespace(type="thinking", thinking="hidden"),
                    types.SimpleNamespace(type="text", text=reply),
                ],
                usage=types.SimpleNamespace(input_tokens=120, output_tokens=30),
            )

    class Anthropic:
        def __init__(self, **kwargs):
            clients.append(kwargs)
            self.messages = Messages()

    module = types.ModuleType("anthropic")
    module.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return clients, calls


def _anthropic_answer(**changes):
    values = {
        "question": "q?",
        "chunks": [_chunk(0.9)],
        "refusal_score_threshold": 0.3,
        "model_backend": "anthropic",
        "anthropic_api_key": "test-key",
    }
    return generate_answer(**{**values, **changes})


def _use_anthropic(client, manifest_path: Path, api_key: str = "test-key") -> None:
    """Switch a field test client to the Anthropic backend on the seed-42 data."""
    settings = client.app.state.settings
    settings.chroma_collection = FIELD_COLLECTION
    settings.refusal_score_threshold = 0.0  # let the question reach the model
    settings.model_backend = "anthropic"
    settings.anthropic_api_key = api_key
    settings.corpus_manifest_path = str(manifest_path)


def test_guard_blocks_when_manifest_synthetic_false(tmp_path):
    # Only the JSON value `true` counts.
    for value in (False, None, "true", 1):
        path, metadata = _manifest(tmp_path, synthetic=value)
        with pytest.raises(SyntheticCorpusGuardError, match="manifest"):
            assert_synthetic_corpus_allowed(path, metadata)
    # The collection must say it too.
    path, metadata = _manifest(tmp_path)
    for value in (False, None, "true", 1):
        with pytest.raises(SyntheticCorpusGuardError, match="collection"):
            assert_synthetic_corpus_allowed(path, {**metadata, "synthetic": value})


def test_guard_blocks_when_collection_hash_mismatches(tmp_path):
    path, metadata = _manifest(tmp_path)
    wrong_hash = {**metadata, "manifest_sha256": "0" * 64}
    for bad in (wrong_hash, {"synthetic": True}, {}, None):
        with pytest.raises(SyntheticCorpusGuardError, match="collection"):
            assert_synthetic_corpus_allowed(path, bad)
    # One more byte in the manifest: it is no longer the ingested one.
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SyntheticCorpusGuardError, match="not ingested from"):
        assert_synthetic_corpus_allowed(path, metadata)


def test_guard_blocks_when_manifest_missing(tmp_path):
    _, metadata = _manifest(tmp_path)
    not_json = tmp_path / "not_json.json"
    not_json.write_text("{synthetic: true", "utf-8")
    not_a_dict = tmp_path / "list.json"
    not_a_dict.write_text('["synthetic", true]', "utf-8")
    for path in (tmp_path / "no_such.json", tmp_path, not_json, not_a_dict):
        with pytest.raises(SyntheticCorpusGuardError, match="manifest"):
            assert_synthetic_corpus_allowed(path, metadata)


def test_guard_allows_matching_synthetic_manifest_and_collection(
    tmp_path, seed42_corpus_dir, field_chroma_collection
):
    path, metadata = _manifest(tmp_path)
    assert assert_synthetic_corpus_allowed(path, metadata) is None
    # The real ingest stamps the collection, and Chroma keeps the bool.
    stored = get_collection_metadata(FIELD_COLLECTION)
    assert stored["synthetic"] is True
    assert_synthetic_corpus_allowed(seed42_corpus_dir.parent / "manifest.json", stored)


def test_guard_failure_never_degrades_to_fallback_chunks(
    monkeypatch, tmp_path, field_test_client, field_chroma_collection, mock_jwks_server
):
    _no_ollama(monkeypatch)
    clients, calls = _fake_anthropic(monkeypatch)
    path, metadata = _manifest(tmp_path)
    wrong_hash = {**metadata, "manifest_sha256": "0" * 64}
    not_synthetic, its_metadata = _manifest(tmp_path, False, "not_synthetic.json")
    blocked = [(path, wrong_hash), (path, None), (not_synthetic, its_metadata)]
    for field_mode in (False, True):
        for manifest_path, collection_metadata in blocked:
            for chunks in ([_chunk(0.9)], []):  # no refusal hides the failure
                with pytest.raises(SyntheticCorpusGuardError):
                    _anthropic_answer(
                        chunks=chunks,
                        field_mode=field_mode,
                        manifest_path=str(manifest_path),
                        collection_metadata=collection_metadata,
                    )

    # The API: the collection was not ingested from this manifest. HTTP 503
    # with a fixed body: no chunk text, no fallback answer.
    _use_anthropic(field_test_client, path)
    response = field_test_client.post(
        "/api/ask", json=ASK, headers=_headers(mock_jwks_server, "leasing")
    )
    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "Language model unavailable"}
    assert clients == [] and calls == []  # no client was made, nothing was sent

    # A guard error from inside the model call is not swallowed either.
    def blocked_call(*_):
        raise SyntheticCorpusGuardError("blocked in the call")

    monkeypatch.setattr("field.llm_anthropic.generate_anthropic_answer", blocked_call)
    for field_mode in (False, True):
        with pytest.raises(SyntheticCorpusGuardError, match="blocked in the call"):
            _anthropic_answer(
                field_mode=field_mode,
                manifest_path=str(path),
                collection_metadata=metadata,
            )


def test_anthropic_backend_boot_exits_nonzero_on_guard_failure_regardless_of_field_mode_or_insecure_defaults(  # noqa: E501
    monkeypatch, tmp_path, seed42_corpus_dir, field_chroma_collection, mock_jwks_server
):
    monkeypatch.chdir(tmp_path)  # no `.env` here
    ingested = seed42_corpus_dir.parent / "manifest.json"
    other, _ = _manifest(tmp_path)  # synthetic, but not the ingested manifest
    not_synthetic, _ = _manifest(tmp_path, False, "not_synthetic.json")
    env = {
        **mock_jwks_server.env(),
        "DOCMIND_MODEL_BACKEND": "anthropic",
        # Real secrets, so the insecure-defaults check never stops the boot.
        "DOCMIND_JWT_SECRET_KEY": "t10-test-secret-" * 3,
        "DOCMIND_ADMIN_PASSWORD": "t10-admin-password",
        "DOCMIND_DEMO_PASSWORD": "t10-demo-password",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    def boot(manifest: Path, collection: str = FIELD_COLLECTION):
        monkeypatch.setenv("DOCMIND_CORPUS_MANIFEST_PATH", str(manifest))
        monkeypatch.setenv("DOCMIND_CHROMA_COLLECTION", collection)
        return create_app()

    for field_mode in ("true", "false"):
        for insecure in ("true", "false"):
            monkeypatch.setenv("DOCMIND_FIELD_MODE", field_mode)
            monkeypatch.setenv("DOCMIND_ALLOW_INSECURE_DEFAULTS", insecure)
            monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
            with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
                boot(ingested)
            monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
            for manifest in (not_synthetic, other, tmp_path / "no_such.json"):
                with pytest.raises(SyntheticCorpusGuardError):
                    boot(manifest)
            with pytest.raises(SyntheticCorpusGuardError, match="missing"):
                boot(ingested, collection="no_such_collection")
            # Positive control: the matching manifest and collection boot.
            app = boot(ingested)
            assert app.state.settings.model_backend == "anthropic"
            # No upload route with this backend: an upload is not synthetic.
            assert "/api/upload" not in app.openapi()["paths"]
            assert "/api/ask" in app.openapi()["paths"]

    # A real process: nothing listens on port 0, so Chroma runs in memory
    # with no collection. The import of the app fails and the exit is not 0.
    monkeypatch.setenv("DOCMIND_FIELD_MODE", "false")
    monkeypatch.setenv("DOCMIND_ALLOW_INSECURE_DEFAULTS", "true")
    monkeypatch.setenv("DOCMIND_CHROMA_PORT", "0")
    monkeypatch.setenv("DOCMIND_CORPUS_MANIFEST_PATH", str(ingested))
    result = subprocess.run(
        [sys.executable, "-c", "import docmind.app"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "SyntheticCorpusGuardError" in result.stderr


def test_anthropic_uses_api_key_from_settings_without_os_environ(
    monkeypatch,
    tmp_path,
    seed42_corpus_dir,
    field_test_client,
    field_chroma_collection,
    mock_jwks_server,
):
    # The key is in a dotenv file only, never in the process environment.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env_file = tmp_path / "t10.env"
    env_file.write_text("ANTHROPIC_API_KEY=key-from-the-env-file\n", "utf-8")
    key = Settings(_env_file=env_file).anthropic_api_key
    assert key == "key-from-the-env-file"

    _no_ollama(monkeypatch)
    clients, calls = _fake_anthropic(monkeypatch)
    _use_anthropic(field_test_client, seed42_corpus_dir.parent / "manifest.json", key)
    headers = _headers(mock_jwks_server, "leasing")
    body = _body(field_test_client.post("/api/ask", json=ASK, headers=headers))

    assert "ANTHROPIC_API_KEY" not in os.environ
    assert clients == [{"api_key": "key-from-the-env-file"}]
    (call,) = calls
    assert (call["model"], call["max_tokens"]) == ("claude-haiku-5-5", MAX_TOKENS)
    assert set(call) == {"model", "max_tokens", "system", "messages"}
    assert call["system"].startswith("You are DocMind")
    (message,) = call["messages"]
    assert message["role"] == "user" and "<DOCUMENT_CHUNK" in message["content"]
    # The text block is the answer. The thinking block is not in it.
    assert body["answer"] == f"A dog costs $45 a month [{PET_V2}, p.2]."
    assert (body["model"], body["refused"]) == ("claude-haiku-5-5", False)
    assert (body["input_tokens"], body["output_tokens"]) == (120, 30)

    # A refusal from the model: the one fixed payload, with no token counts.
    _fake_anthropic(monkeypatch, "REFUSE: not in the documents")
    refusal = _body(field_test_client.post("/api/ask", json=ASK, headers=headers))
    assert refusal == FIXED


def test_ollama_backend_works_without_anthropic_installed(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # the import now fails
    with pytest.raises(ImportError):
        importlib.import_module("anthropic")
    # The backend module still loads, and the Ollama app still boots.
    importlib.reload(importlib.import_module("field.llm_anthropic"))
    monkeypatch.setenv("DOCMIND_MODEL_BACKEND", "ollama")
    assert create_app().state.settings.model_backend == "ollama"

    calls = _fake_ollama(monkeypatch, ANSWER)
    plain = generate_answer("q?", [_chunk(0.9)], model="qwen3:14b")
    in_field = generate_answer(
        "q?",
        [_chunk(0.9)],
        model="qwen3:14b",
        field_mode=True,
        refusal_score_threshold=0.3,
    )
    assert len(calls) == 2
    assert (plain.model, in_field.model) == ("qwen3:14b", "qwen3:14b")
    assert (plain.input_tokens, plain.output_tokens) == (None, None)
    assert (in_field.input_tokens, in_field.output_tokens) == (11, 7)
    # A response with no real count gives None, as a dict or as an object.
    assert chat._token_count({}, "eval_count") is None
    assert chat._token_count({"eval_count": True}, "eval_count") is None
    assert chat._token_count(MagicMock(), "eval_count") is None
    assert chat._token_count(types.SimpleNamespace(eval_count=7), "eval_count") == 7

    # The Anthropic backend with no package: a model failure in field mode,
    # and the local fallback off field mode. No crash at import.
    path, metadata = _manifest(tmp_path)
    proof = {"manifest_path": str(path), "collection_metadata": metadata}
    with pytest.raises(LLMUnavailableError):
        _anthropic_answer(field_mode=True, **proof)
    assert _anthropic_answer(**proof).model == "fallback"
