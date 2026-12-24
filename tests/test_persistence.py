"""Documents and sessions survive a restart (ticket 53).

A "restart" here is a second `create_app()` on the same data folder. It binds
the stores again and starts with no cache, so everything it shows came from the
SQLite file (docmind.db, the file that holds users).
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from docmind.api import ask as ask_router
from docmind.api import auth as auth_router
from docmind.api import upload as upload_router
from docmind.app import create_app
from docmind.core.auth import create_access_token
from docmind.core.ingest import Chunk, IngestedDocument
from docmind.core.retrieval import reset_client
from docmind.core.session import SessionStore, session_store
from docmind.core.store import DocumentStore, document_store


def _boot(data_dir):
    """A new app on the data folder, as a restarted server would be."""
    app = create_app()
    settings = app.state.settings
    settings.upload_dir = str(data_dir / "uploads")
    settings.chroma_host = "localhost"
    settings.chroma_port = 0
    settings.chroma_collection = "persistence"
    settings.upload_rate_limit = "10000/minute"
    settings.ask_rate_limit = "10000/minute"
    for module in (ask_router, auth_router, upload_router):
        module.limiter._storage.reset()
    return app


def _as(app, user):
    settings = app.state.settings
    token = create_access_token(
        subject=user,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expire_minutes=60,
    )
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def data_dir(tmp_path):
    reset_client()
    return tmp_path / "data"


def _answer(mock_ollama, text="It is a test."):
    mock_ollama.Client.return_value.chat.return_value = {"message": {"content": text}}


class TestRestart:
    @patch("docmind.core.chat.ollama_lib")
    def test_a_second_app_lists_the_documents_and_continues_the_session(
        self, mock_ollama, data_dir, sample_pdf_bytes
    ):
        _answer(mock_ollama)
        first = _boot(data_dir)
        with _as(first, "alice") as c:
            up = c.post(
                "/api/upload",
                files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")},
            )
            assert up.status_code == 201
            doc_id = up.json()["document_id"]
            ask = c.post(
                "/api/ask", json={"question": "First question?", "session_id": "s-1"}
            )
            assert ask.status_code == 200

        second = _boot(data_dir)  # the restart: empty caches, same file
        with _as(second, "alice") as c:
            docs = c.get("/api/documents").json()
            assert [d["document_id"] for d in docs] == [doc_id]
            assert docs[0]["filename"] == "a.pdf"
            again = c.post(
                "/api/ask", json={"question": "Second question?", "session_id": "s-1"}
            )
            assert again.status_code == 200
            assert again.json()["session_id"] == "s-1"
            # The first question went to the model as context.
            assert "First question?" in str(
                mock_ollama.Client.return_value.chat.call_args
            )

        third = _boot(data_dir)
        turns = session_store.get("s-1").turns
        assert [t.question for t in turns] == ["First question?", "Second question?"]
        assert third is not None

    @patch("docmind.core.chat.ollama_lib")
    def test_isolation_between_users_holds_after_a_restart(
        self, mock_ollama, data_dir, sample_pdf_bytes
    ):
        _answer(mock_ollama)
        first = _boot(data_dir)
        with _as(first, "alice") as c:
            c.post(
                "/api/upload",
                files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")},
            )
            c.post("/api/ask", json={"question": "Secret?", "session_id": "alice-s"})

        second = _boot(data_dir)
        with _as(second, "bob") as c:
            assert c.get("/api/documents").json() == []
            hijack = c.post(
                "/api/ask",
                json={"question": "What did alice ask?", "session_id": "alice-s"},
            )
            assert hijack.json()["session_id"] != "alice-s"
        assert session_store.get("alice-s").user_id == "alice"
        assert [t.question for t in session_store.get("alice-s").turns] == ["Secret?"]

    def test_an_upgrade_starts_empty_and_leaves_old_upload_files(self, data_dir):
        old = data_dir / "uploads" / "old-upload.pdf"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"%PDF-1.4 old")
        app = _boot(data_dir)
        with _as(app, "alice") as c:
            assert c.get("/api/documents").json() == []
        assert old.read_bytes() == b"%PDF-1.4 old"

    def test_the_file_is_private(self, data_dir):
        app = _boot(data_dir)
        with _as(app, "alice") as c:
            c.get("/api/documents")
        assert ((data_dir / "docmind.db").stat().st_mode & 0o777) == 0o600


def _doc(doc_id="d1", filename="a.txt"):
    chunks = [
        Chunk(text="one", doc_id=doc_id, page_number=1, chunk_index=0,
              source_filename=filename),
        Chunk(text="two", doc_id=doc_id, page_number=2, chunk_index=1,
              source_filename=filename, page_label="Sheet:2-11"),
    ]  # fmt: skip
    return IngestedDocument(
        doc_id=doc_id, filename=filename, total_pages=2, chunks=chunks
    )


class TestDocumentStore:
    def test_round_trip_keeps_the_chunks_and_the_order(self, tmp_path):
        store = DocumentStore(tmp_path / "docmind.db")
        store.save(_doc("d1"), owner_id="alice")
        store.save(_doc("d2", "b.txt"), owner_id="bob")
        store.save(_doc("d1"), owner_id="alice")  # saved again: same place
        assert [r.doc_id for r in store.list_all()] == ["d1", "d2"]
        assert [r.doc_id for r in store.list_for_owner("bob")] == ["d2"]
        assert store.get("d1").chunk_count == 2
        assert store.get("nope") is None
        # A new store object on the same file sees it all, chunks included.
        got = DocumentStore(tmp_path / "docmind.db").get_ingested("d1")
        assert got == _doc("d1")
        assert DocumentStore(tmp_path / "docmind.db").get_ingested("nope") is None

    def test_reset_empties_the_store_and_does_not_make_a_file(self, tmp_path):
        path = tmp_path / "docmind.db"
        store = DocumentStore(path)
        store.reset()
        assert not path.exists()
        store.save(_doc())
        store.reset()
        assert store.list_all() == []

    def test_an_unbound_store_says_so(self):
        with pytest.raises(RuntimeError, match="not bound"):
            DocumentStore().list_all()

    def test_the_path_can_be_a_function(self, tmp_path):
        where = [tmp_path / "one.db"]
        store = DocumentStore(lambda: where[0])
        store.save(_doc())
        where[0] = tmp_path / "two.db"
        assert store.list_all() == []


class TestSessionStore:
    def test_turns_survive_in_a_new_store_object(self, tmp_path):
        path = tmp_path / "docmind.db"
        session = SessionStore(path).get_or_create("s-1", "alice")
        session.add_turn("q1", "a1")
        session.add_turn("q2", "a2")
        loaded = SessionStore(path).get("s-1")
        assert loaded is not None and loaded.user_id == "alice"
        assert [(t.question, t.answer) for t in loaded.turns] == [
            ("q1", "a1"),
            ("q2", "a2"),
        ]
        assert SessionStore(path).get("missing") is None

    def test_another_user_gets_a_new_session_and_the_owner_keeps_theirs(self, tmp_path):
        path = tmp_path / "docmind.db"
        SessionStore(path).get_or_create("shared", "alice").add_turn("q", "a")
        fresh = SessionStore(path)
        other = fresh.get_or_create("shared", "bob")
        assert other.id != "shared" and other.turns == []
        assert fresh.get("shared").user_id == "alice"

    def test_a_session_is_the_same_object_each_time(self, tmp_path):
        store = SessionStore(tmp_path / "docmind.db")
        assert store.get_or_create("s", "alice") is store.get_or_create("s", "alice")

    def test_reset_forgets_sessions_and_turns(self, tmp_path):
        path = tmp_path / "docmind.db"
        store = SessionStore(path)
        store.get_or_create("s", "alice").add_turn("q", "a")
        store.reset()
        assert store.get("s") is None
        assert SessionStore(path).get("s") is None

    def test_two_users_naming_one_new_id_at_once_never_share_it(self, tmp_path):
        path = tmp_path / "docmind.db"
        store = SessionStore(path)

        def ask(i):
            user = f"user{i % 2}"
            return user, store.get_or_create("race", user)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(ask, range(40)))
        assert all(session.user_id == user for user, session in results)
        holders = {user for user, session in results if session.id == "race"}
        assert len(holders) == 1  # one user holds the id; the other got new ids
        assert SessionStore(path).get("race").user_id == holders.pop()

    def test_an_id_taken_by_another_process_gives_a_new_session(self, tmp_path):
        path = tmp_path / "docmind.db"
        first, second = SessionStore(path), SessionStore(path)
        assert first.get_or_create("shared", "alice").id == "shared"
        # `get_or_create` finds alice's row first and makes a new id.
        mine = second.get_or_create("shared", "bob")
        assert mine.id != "shared" and mine.user_id == "bob"
        # The race: bob's process missed the row, then alice's insert won. `_new`
        # reads the owner back and must not hand bob alice's id.
        raced = SessionStore(path)._new("shared", "bob")
        assert raced.id != "shared" and raced.user_id == "bob"
        assert SessionStore(path).get("shared").user_id == "alice"

    def test_a_held_session_keeps_writing_to_the_file_it_came_from(self, tmp_path):
        where = [tmp_path / "a.db"]
        store = SessionStore(lambda: where[0])
        held = store.get_or_create("s1", "alice")
        where[0] = tmp_path / "b.db"  # the upload folder changes while it is held
        held.add_turn("q", "a")
        assert [
            t.question for t in SessionStore(tmp_path / "a.db").get("s1").turns
        ] == ["q"]
        assert SessionStore(tmp_path / "b.db").get("s1") is None

    def test_without_a_file_sessions_live_in_memory(self):
        store = SessionStore()
        session = store.create("alice")
        session.add_turn("q", "a")
        assert store.get(session.id) is session
        store.reset()
        assert store.get(session.id) is None


def test_the_module_stores_are_bound_by_create_app(data_dir):
    _boot(data_dir)
    assert document_store.list_all() == []
    assert (data_dir / "docmind.db").exists()
