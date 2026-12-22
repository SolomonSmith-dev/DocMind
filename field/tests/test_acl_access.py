"""T8: group access control in retrieval, Chroma outages and group sessions.

No test calls a language model or the network.
"""

import json
import shutil
from unittest.mock import MagicMock, patch

import httpx
import pytest

from docmind.core import retrieval
from docmind.core.session import session_store
from field.acl import build_chroma_acl_where
from field.ingest import run_ingest
from field.tests._ingest_fixtures import FIELD_COLLECTION

RENT_FINANCE = "finance/rent_increase_schedule_2026.pdf"
RENT_LEASES = "leases/rent_increase_schedule_2026.pdf"
SMOKING = "policies/smoking_policy.docx"
MANAGERS = {"acl_managers": {"$eq": True}}
LEASING = {"acl_leasing": {"$eq": True}}
CURRENT = {"is_superseded": {"$eq": False}}


def _rent_sha(corpus_dir) -> str:
    manifest = json.loads((corpus_dir.parent / "manifest.json").read_text("utf-8"))
    by_path = {f["rel_path"]: f for f in manifest["files"]}
    sha = by_path[RENT_FINANCE]["content_sha256"]
    assert by_path[RENT_LEASES]["content_sha256"] == sha
    return sha


def _bearer(harness, groups: list[str], sub: str = "sub-devon.brooks") -> dict:
    token = harness.mint_token("leasing", sub=sub, groups=groups)
    return {"Authorization": f"Bearer {token}"}


def test_retrieve_fails_closed_on_empty_groups(_field_chroma_client):
    # The where shapes of the design (one filter, inside the Chroma query).
    assert build_chroma_acl_where(["leasing"]) == {"$and": [LEASING, CURRENT]}
    assert build_chroma_acl_where(["managers", "leasing"], True) == {
        "$or": [MANAGERS, LEASING]
    }
    assert build_chroma_acl_where(["leasing"], include_superseded=True) == LEASING
    assert build_chroma_acl_where(["managers", "leasing"], doc_id="d1") == {
        "$and": [{"$or": [MANAGERS, LEASING]}, CURRENT, {"doc_id": {"$eq": "d1"}}]
    }
    with pytest.raises(PermissionError):
        build_chroma_acl_where([])

    # No groups: denied before any Chroma call, with or without the bypass.
    store = MagicMock()
    retrieval.set_client(store)
    try:
        for groups in (None, (), []):
            for bypass in (False, True):
                with pytest.raises(PermissionError):
                    retrieval.retrieve_chunks(
                        "rent roll",
                        allowed_groups=groups,
                        field_mode=True,
                        _bypass_acl_for_negative_control=bypass,
                    )
        assert store.mock_calls == []
    finally:
        retrieval.reset_client()

    # An empty collection gives no chunks; reading metadata never creates one.
    retrieval.set_client(_field_chroma_client)
    try:
        assert (
            retrieval.retrieve_chunks(
                "rent", "t8_empty", allowed_groups=("managers",), field_mode=True
            )
            == []
        )
        assert retrieval.get_collection_metadata("t8_missing", field_mode=True) is None
        names = {c.name for c in _field_chroma_client.list_collections()}
        assert "t8_missing" not in names
        assert retrieval.get_collection_metadata("t8_empty", field_mode=True) == {
            "hnsw:space": "cosine"
        }
    finally:
        _field_chroma_client.delete_collection("t8_empty")
        retrieval.reset_client()


def test_chroma_mid_run_outage_returns_503_and_reconnects_on_recovery(
    field_test_client, field_chroma_collection, _field_chroma_client, mock_jwks_server
):
    # chromadb.HttpClient is replaced by a stand-in that forwards to the
    # in-process client until its transport goes down. The client is not
    # injected, so get_client() caches and rebuilds it as in production.
    state = {"down": False, "built": 0}

    class FlakyHttpClient:
        def __getattr__(self, name):
            if state["down"]:
                raise httpx.ConnectError("[Errno 61] Connection refused")
            return getattr(_field_chroma_client, name)

    def http_client(host, port):
        state["built"] += 1
        return FlakyHttpClient()

    client = field_test_client
    settings = client.app.state.settings
    settings.chroma_host, settings.chroma_port = "chromadb.test", 8000
    settings.chroma_persist_dir = ""
    settings.chroma_collection = FIELD_COLLECTION
    headers = _bearer(mock_jwks_server, ["leasing"])
    body = {"question": "What is the pet policy?"}

    with patch.object(retrieval.chromadb, "HttpClient", http_client):
        retrieval.reset_client()
        first = client.post("/api/query", json=body, headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["results"]
        assert client.post("/api/query", json=body, headers=headers).status_code == 200
        assert state["built"] == 1  # the cached client served the second call

        state["down"] = True
        down = client.post("/api/query", json=body, headers=headers)
        assert down.status_code == 503, down.text
        assert retrieval._client is None and retrieval._client_key is None
        # Still down: the reconnect fails closed too, on both routes.
        assert client.post("/api/query", json=body, headers=headers).status_code == 503
        assert client.post("/api/ask", json=body, headers=headers).status_code == 503
        assert state["built"] == 3
        assert client.get("/health").status_code == 200

        state["down"] = False
        back = client.post("/api/query", json=body, headers=headers)
        assert back.status_code == 200, back.text
        assert back.json() == first.json()
        assert state["built"] == 4


def test_cross_folder_duplicate_enforces_group_intersection(
    seed42_corpus_dir, field_chroma_collection
):
    # finance/ is managers only; leases/ is managers and leasing. The one
    # stored copy keeps the intersection: managers.
    doc_id = _rent_sha(seed42_corpus_dir)[:16]

    def retrieve(groups, bypass=False):
        return retrieval.retrieve_chunks(
            "rent increase schedule 2026",
            FIELD_COLLECTION,
            top_k=20,
            doc_id=doc_id,
            allowed_groups=groups,
            field_mode=True,
            _bypass_acl_for_negative_control=bypass,
        )

    managers = retrieve(("managers",))
    assert managers and {r.rel_path for r in managers} == {RENT_FINANCE}
    assert retrieve(("leasing", "managers")) == managers
    for groups in (("leasing",), ("maintenance",), ("leasing", "maintenance")):
        assert retrieve(groups) == [], groups
    # Control: the chunks are there; only the where clause keeps leasing out.
    assert retrieve(("leasing",), bypass=True) == managers


def test_disjoint_duplicate_rejected_with_zero_chunks(
    tmp_path, seed42_corpus_dir, access_rules_fixture, field_chroma_collection
):
    corpus = tmp_path / "files"
    for rel_path in (RENT_FINANCE, RENT_LEASES, SMOKING):
        (corpus / rel_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(seed42_corpus_dir / rel_path, corpus / rel_path)
    sha = _rent_sha(seed42_corpus_dir)

    # With leases/ for leasing only, the two copies share no group.
    report = run_ingest(
        corpus,
        access_rules_fixture.disjoint_path,
        seed42_corpus_dir.parent / "manifest.json",
        collection="t8_disjoint",
        reset_collection=True,
    )
    try:
        failures = [(f["rel_path"], f["reason_code"]) for f in report["failures"]]
        assert sorted(failures) == [
            (RENT_FINANCE, "ACL_EMPTY_INTERSECTION"),
            (RENT_LEASES, "ACL_EMPTY_INTERSECTION"),
        ]
        collection = retrieval.get_client().get_collection("t8_disjoint")
        assert collection.get(where={"content_sha256": sha})["ids"] == []
        every_group = ("managers", "leasing", "maintenance")
        for groups in (*((g,) for g in every_group), every_group):
            for bypass in (False, True):
                assert (
                    retrieval.retrieve_chunks(
                        "rent increase schedule 2026",
                        "t8_disjoint",
                        top_k=20,
                        doc_id=sha[:16],
                        allowed_groups=groups,
                        field_mode=True,
                        _bypass_acl_for_negative_control=bypass,
                    )
                    == []
                ), (groups, bypass)
        # The rest of the batch was stored and is readable.
        smoking = retrieval.retrieve_chunks(
            "smoking policy",
            "t8_disjoint",
            allowed_groups=("leasing",),
            field_mode=True,
        )
        assert smoking and {r.rel_path for r in smoking} == {SMOKING}
    finally:
        retrieval.get_client().delete_collection("t8_disjoint")


def test_group_change_starts_fresh_session_in_field_mode(
    field_test_client, field_chroma_collection, mock_jwks_server
):
    client = field_test_client
    client.app.state.settings.chroma_collection = FIELD_COLLECTION
    answer = MagicMock(
        answer="Pets are allowed with a deposit.",
        citations=[],
        model="test",
        chunks_used=1,
        confidence=0.7,
        low_confidence=False,
    )

    def ask(groups):
        resp = client.post(
            "/api/ask",
            json={"question": "What is the pet policy?", "session_id": "s-1"},
            headers=_bearer(mock_jwks_server, groups),
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["session_id"]

    with patch("docmind.api.ask.generate_answer", return_value=answer) as gen:
        assert ask(["leasing"]) == "s-1"
        assert ask(["leasing"]) == "s-1"
        prior = gen.call_args.kwargs["prior_turns"]
        assert [t.question for t in prior] == ["What is the pet policy?"]

        # Same user, new group: a fresh session with no history.
        fresh = ask(["maintenance", "leasing"])
        assert fresh != "s-1"
        assert gen.call_args.kwargs["prior_turns"] is None
        # The chunks given to the model follow the new groups.
        chunk_paths = {c.rel_path for c in gen.call_args.kwargs["chunks"]}
        managers_only = ("finance/", "executive/", "vendors/")
        assert chunk_paths
        assert not any(p.startswith(managers_only) for p in chunk_paths)

    assert session_store.get("s-1").user_id == "sub-devon.brooks|leasing"
    assert session_store.get(fresh).user_id == "sub-devon.brooks|leasing,maintenance"
    assert len(session_store.get("s-1").turns) == 2
