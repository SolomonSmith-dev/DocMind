"""Local user accounts in one SQLite file (ADR-0002).

An operator adds a user with `docmind create-user`. Only a bcrypt hash is
stored. The file sits next to the upload folder, so the same Docker volume
keeps both. A connection is opened for each call: nothing is held between
requests, and a missing file is never created by a login attempt.
"""

import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import bcrypt

DB_NAME = "docmind.db"
MIN_PASSWORD_CHARS = 8
MAX_PASSWORD_BYTES = 72  # bcrypt reads no more than this
_USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


class UserError(ValueError):
    """The username or password is not acceptable."""


class UserExistsError(UserError):
    """The username is taken."""


def normalize_username(username: str) -> str:
    """Lower-case the name. It becomes the token subject and the document owner."""
    return username.strip().lower()


def users_db_path(upload_dir: str) -> Path:
    """The SQLite file: in the folder that holds the upload folder."""
    return Path(upload_dir).parent / DB_NAME


class UserStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def create(self, username: str, password: str) -> str:
        """Add a user and return the stored name. Raises UserError."""
        name = normalize_username(username)
        if not _USERNAME.fullmatch(name):
            raise UserError(
                "username: 1 to 64 characters of a-z, 0-9, dot, dash or underscore, "
                "starting with a letter or digit"
            )
        if len(password) < MIN_PASSWORD_CHARS:
            raise UserError(f"password: at least {MIN_PASSWORD_CHARS} characters")
        encoded = password.encode()
        if len(encoded) > MAX_PASSWORD_BYTES:
            raise UserError(f"password: at most {MAX_PASSWORD_BYTES} bytes")
        hashed = bcrypt.hashpw(encoded, bcrypt.gensalt()).decode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new_file = not self.path.exists()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(_SCHEMA)
            try:
                with db:
                    db.execute(
                        "INSERT INTO users VALUES (?, ?, ?)",
                        (name, hashed, datetime.now(UTC).isoformat()),
                    )
            except sqlite3.IntegrityError as exc:
                raise UserExistsError(f"user {name!r} already exists") from exc
        if is_new_file:
            os.chmod(self.path, 0o600)  # hashes only, but keep them private
        return name

    def authenticate(self, username: str, password: str) -> str | None:
        """Return the stored name when the password is right, else None."""
        encoded = password.encode()
        if not self.path.exists() or len(encoded) > MAX_PASSWORD_BYTES:
            return None
        name = normalize_username(username)
        with closing(sqlite3.connect(self.path)) as db:
            try:
                row = db.execute(
                    "SELECT password_hash FROM users WHERE username = ?", (name,)
                ).fetchone()
            except sqlite3.OperationalError:  # file exists, no table yet
                return None
        if row is None:
            return None
        return name if bcrypt.checkpw(encoded, row[0].encode()) else None
