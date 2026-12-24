"""Tests for SQLite users and the `docmind create-user` command (ADR-0002).

Covers:
- UserStore: create, refuse a taken name, check a password, store only a hash
- The CLI, called as main([...]): password from stdin or the prompt
- A CLI user gets a token from POST /api/auth/token; a wrong password is refused
"""

import io
import os
import sqlite3
import stat
import sys

import pytest
from fastapi.testclient import TestClient

from docmind import cli
from docmind.api import auth as auth_router
from docmind.app import create_app
from docmind.users import UserError, UserExistsError, UserStore, users_db_path

PASSWORD = "correct horse battery"


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "docmind.db")


@pytest.fixture
def app_in_tmp(tmp_path):
    """An app whose upload folder (and so users file) is in tmp_path."""
    app = create_app()
    app.state.settings.upload_dir = str(tmp_path / "uploads")
    auth_router.limiter._storage.reset()
    return app


def _login(app, username, password):
    with TestClient(app) as c:
        return c.post(
            "/api/auth/token", json={"username": username, "password": password}
        )


class TestUserStore:
    def test_right_password_returns_the_name(self, store):
        store.create("alice", PASSWORD)
        assert store.authenticate("alice", PASSWORD) == "alice"

    def test_wrong_password_and_unknown_user_return_none(self, store):
        store.create("alice", PASSWORD)
        assert store.authenticate("alice", "not the password") is None
        assert store.authenticate("bob", PASSWORD) is None

    def test_only_a_bcrypt_hash_is_stored(self, store):
        store.create("alice", PASSWORD)
        assert PASSWORD.encode() not in store.path.read_bytes()
        with sqlite3.connect(store.path) as db:
            (stored,) = db.execute("SELECT password_hash FROM users").fetchone()
        assert stored.startswith("$2")

    def test_taken_name_is_refused_in_any_case(self, store):
        store.create("alice", PASSWORD)
        with pytest.raises(UserExistsError):
            store.create("ALICE", "another password")
        assert store.authenticate("alice", PASSWORD) == "alice"

    def test_name_is_stored_in_lower_case(self, store):
        assert store.create("  Alice ", PASSWORD) == "alice"
        assert store.authenticate("ALICE", PASSWORD) == "alice"

    @pytest.mark.parametrize("name", ["", "a b", "a/b", "-alice", "x" * 65, "é"])
    def test_bad_username_is_refused(self, store, name):
        with pytest.raises(UserError):
            store.create(name, PASSWORD)

    @pytest.mark.parametrize("password", ["short", "x" * 73, "é" * 37])
    def test_bad_password_is_refused(self, store, password):
        with pytest.raises(UserError):
            store.create("alice", password)

    def test_overlong_password_is_a_failed_login_not_an_error(self, store):
        store.create("alice", PASSWORD)
        assert store.authenticate("alice", "x" * 200) is None

    def test_login_does_not_create_the_file(self, store):
        assert store.authenticate("alice", PASSWORD) is None
        assert not store.path.exists()

    def test_file_exists_without_table_is_a_failed_login(self, store):
        sqlite3.connect(store.path).close()
        assert store.authenticate("alice", PASSWORD) is None

    def test_file_is_private_to_the_owner(self, store):
        store.create("alice", PASSWORD)
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600

    def test_path_is_next_to_the_upload_folder(self):
        assert str(users_db_path("data/uploads")) == "data/docmind.db"


class TestCreateUserCommand:
    def test_password_from_stdin(self, tmp_path, monkeypatch, capsys):
        db = tmp_path / "docmind.db"
        monkeypatch.setattr(sys, "stdin", io.StringIO(PASSWORD + "\n"))
        assert (
            cli.main(["create-user", "alice", "--password-stdin", "--db", str(db)]) == 0
        )
        assert "created user alice" in capsys.readouterr().out
        assert UserStore(db).authenticate("alice", PASSWORD) == "alice"

    def test_prompt_asks_twice_and_does_not_print_the_password(
        self, tmp_path, monkeypatch, capsys
    ):
        db = tmp_path / "docmind.db"
        prompts = []

        def fake_getpass(prompt):
            prompts.append(prompt)
            return PASSWORD

        monkeypatch.setattr(cli.getpass, "getpass", fake_getpass)
        assert cli.main(["create-user", "alice", "--db", str(db)]) == 0
        assert len(prompts) == 2
        captured = capsys.readouterr()
        assert PASSWORD not in captured.out + captured.err
        assert UserStore(db).authenticate("alice", PASSWORD) == "alice"

    def test_prompt_with_two_different_passwords_creates_nobody(
        self, tmp_path, monkeypatch, capsys
    ):
        db = tmp_path / "docmind.db"
        answers = iter([PASSWORD, "something else entirely"])
        monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: next(answers))
        assert cli.main(["create-user", "alice", "--db", str(db)]) == 1
        assert "differ" in capsys.readouterr().err
        assert not db.exists()

    def test_existing_name_is_refused(self, tmp_path, monkeypatch, capsys):
        db = tmp_path / "docmind.db"
        UserStore(db).create("alice", PASSWORD)
        monkeypatch.setattr(sys, "stdin", io.StringIO("a different password\n"))
        assert (
            cli.main(["create-user", "alice", "--password-stdin", "--db", str(db)]) == 1
        )
        assert "already exists" in capsys.readouterr().err
        assert UserStore(db).authenticate("alice", PASSWORD) == "alice"

    def test_weak_password_is_refused(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(sys, "stdin", io.StringIO("short\n"))
        db = tmp_path / "docmind.db"
        assert (
            cli.main(["create-user", "alice", "--password-stdin", "--db", str(db)]) == 1
        )
        assert "at least 8" in capsys.readouterr().err

    def test_default_file_follows_the_upload_dir_setting(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DOCMIND_UPLOAD_DIR", str(tmp_path / "data" / "uploads"))
        monkeypatch.setattr(sys, "stdin", io.StringIO(PASSWORD + "\n"))
        assert cli.main(["create-user", "alice", "--password-stdin"]) == 0
        assert UserStore(tmp_path / "data" / "docmind.db").authenticate(
            "alice", PASSWORD
        )


class TestLoginWithCliUser:
    def test_cli_user_gets_a_token(self, app_in_tmp, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "stdin", io.StringIO(PASSWORD + "\n"))
        db = tmp_path / "docmind.db"
        assert (
            cli.main(["create-user", "alice", "--password-stdin", "--db", str(db)]) == 0
        )
        resp = _login(app_in_tmp, "alice", PASSWORD)
        assert resp.status_code == 200
        token = resp.json()["access_token"]
        with TestClient(app_in_tmp, headers={"Authorization": f"Bearer {token}"}) as c:
            assert c.get("/api/me").json()["username"] == "alice"

    def test_wrong_password_is_refused(self, app_in_tmp, tmp_path):
        UserStore(tmp_path / "docmind.db").create("alice", PASSWORD)
        assert _login(app_in_tmp, "alice", "not the password").status_code == 401

    def test_any_case_logs_in_as_the_same_owner(self, app_in_tmp, tmp_path):
        UserStore(tmp_path / "docmind.db").create("alice", PASSWORD)
        token = _login(app_in_tmp, "ALICE", PASSWORD).json()["access_token"]
        with TestClient(app_in_tmp, headers={"Authorization": f"Bearer {token}"}) as c:
            assert c.get("/api/me").json()["sub"] == "alice"

    def test_overlong_password_is_401_not_500(self, app_in_tmp, tmp_path):
        UserStore(tmp_path / "docmind.db").create("alice", PASSWORD)
        assert _login(app_in_tmp, "alice", "x" * 200).status_code == 401

    @pytest.mark.parametrize("name", ["demo", "admin"])
    def test_overlong_password_for_an_env_account_is_401_not_500(
        self, app_in_tmp, name
    ):
        assert _login(app_in_tmp, name, "x" * 200).status_code == 401

    def test_sqlite_user_with_an_env_account_name_ignores_the_env_password(
        self, app_in_tmp, tmp_path
    ):
        UserStore(tmp_path / "docmind.db").create("demo", PASSWORD)
        assert _login(app_in_tmp, "demo", "demo1234").status_code == 401
        assert _login(app_in_tmp, "demo", PASSWORD).status_code == 200

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
    def test_unreadable_users_file_never_falls_back_to_the_env_password(
        self, app_in_tmp, tmp_path
    ):
        db = tmp_path / "docmind.db"
        UserStore(db).create("demo", PASSWORD)
        db.chmod(0)
        try:
            with TestClient(app_in_tmp, raise_server_exceptions=False) as c:
                resp = c.post(
                    "/api/auth/token",
                    json={"username": "demo", "password": "demo1234"},
                )
        finally:
            db.chmod(0o600)
        assert resp.status_code == 500

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
    def test_unreadable_data_folder_never_falls_back_to_the_env_password(
        self, app_in_tmp, tmp_path
    ):
        data = tmp_path / "data"
        UserStore(data / "docmind.db").create("demo", PASSWORD)
        app_in_tmp.state.settings.upload_dir = str(data / "uploads")
        data.chmod(0)
        try:
            with TestClient(app_in_tmp, raise_server_exceptions=False) as c:
                resp = c.post(
                    "/api/auth/token",
                    json={"username": "demo", "password": "demo1234"},
                )
        finally:
            data.chmod(0o700)
        assert resp.status_code == 500

    def test_unknown_user_is_refused_when_no_file_exists(self, app_in_tmp, tmp_path):
        assert _login(app_in_tmp, "alice", PASSWORD).status_code == 401
        assert not (tmp_path / "docmind.db").exists()

    def test_env_var_accounts_still_work_as_a_fallback(self, app_in_tmp):
        resp = _login(app_in_tmp, "demo", "demo1234")
        assert resp.status_code == 200
