"""Session store for multi-turn conversation memory.

Each session holds a rolling window of (question, answer) turns. When a
session_id is provided on /api/ask, the last N turns are injected into the
LLM prompt so follow-up questions can reference prior context.

Sessions are kept in the same SQLite file as users (docmind.db), so a restart
keeps them (ticket 53). A loaded session is cached, so `get` returns one object.

Thread safety: the cache is a plain dict, and one process owns the file. For
multi-worker deployments, a cached session can miss a turn that another worker
wrote; use one worker, or drop the cache.
"""

import threading
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from docmind.core.db import PathSource, connect, resolve


@dataclass
class Turn:
    """A single question/answer exchange in a session."""

    question: str
    answer: str


@dataclass
class Session:
    """A conversation session with a rolling history of turns."""

    id: str
    user_id: str
    created_at: str
    turns: list[Turn] = field(default_factory=list)
    # Set by the store that owns the session: writes a turn to the database file.
    _persist: Callable[[str, str], None] | None = field(
        default=None, repr=False, compare=False
    )

    def add_turn(self, question: str, answer: str) -> None:
        self.turns.append(Turn(question=question, answer=answer))
        if self._persist is not None:
            self._persist(question, answer)

    def recent_turns(self, window: int) -> list[Turn]:
        """Return the last `window` turns."""
        return self.turns[-window:] if window > 0 else []


class SessionStore:
    """Registry of sessions. With a database file, sessions survive a restart.

    A session already loaded is kept in a cache, so `get` returns the same
    object each time and `add_turn` on it is written to the file. Without a
    file (`SessionStore()`), sessions live in memory only.
    """

    def __init__(self, source: PathSource | None = None) -> None:
        self._source = source
        self._sessions: dict[str, Session] = {}
        self._cache_path: Path | None = None
        # FastAPI runs the sync ask handler in a thread pool: two requests can
        # name one new session id at the same moment.
        self._lock = threading.RLock()

    def bind(self, source: PathSource) -> None:
        """Point the store at a file (or a function that names it). Drops the cache."""
        with self._lock:
            self._source = source
            self._sessions = {}

    def _path(self) -> Path | None:
        if self._source is None:
            return None
        path = resolve(self._source)
        if path != self._cache_path:  # another file: the cache is not its sessions
            self._sessions = {}
            self._cache_path = path
        return path

    def _adopt(self, session: Session, path: Path | None) -> Session:
        """Cache the session. Its turns go to `path`, the file it came from."""
        if path is not None:
            session._persist = lambda q, a: self._write_turn(path, session.id, q, a)
        self._sessions[session.id] = session
        return session

    @staticmethod
    def _write_turn(path: Path, session_id: str, question: str, answer: str) -> None:
        with closing(connect(path)) as db, db:
            db.execute(
                "INSERT INTO session_turns (session_id, question, answer) "
                "VALUES (?, ?, ?)",
                (session_id, question, answer),
            )

    def _new(self, session_id: str, user_id: str) -> Session:
        session = Session(
            id=session_id,
            user_id=user_id,
            created_at=datetime.now(tz=UTC).isoformat(),
        )
        path = self._path()
        if path is not None:
            with closing(connect(path)) as db, db:
                db.execute(
                    "INSERT OR IGNORE INTO sessions (id, user_id, created_at) "
                    "VALUES (?, ?, ?)",
                    (session.id, session.user_id, session.created_at),
                )
                (owner,) = db.execute(
                    "SELECT user_id FROM sessions WHERE id = ?", (session.id,)
                ).fetchone()
            if owner != user_id:  # another process took this id first
                return self._new(str(uuid.uuid4()), user_id)
        return self._adopt(session, path)

    def _load(self, path: Path, session_id: str) -> Session | None:
        with closing(connect(path)) as db:
            row = db.execute(
                "SELECT id, user_id, created_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            turns = db.execute(
                "SELECT question, answer FROM session_turns "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        session_id, user_id, created_at = row
        return self._adopt(
            Session(session_id, user_id, created_at, [Turn(q, a) for q, a in turns]),
            path,
        )

    def create(self, user_id: str) -> Session:
        with self._lock:
            return self._new(str(uuid.uuid4()), user_id)

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            path = self._path()
            if (cached := self._sessions.get(session_id)) is not None or path is None:
                return cached
            return self._load(path, session_id)

    def reset(self) -> None:
        """Forget every session. The file is left alone when it does not exist."""
        with self._lock:
            path = self._path()
            self._sessions = {}
            if path is not None and path.exists():
                with closing(connect(path)) as db, db:
                    db.execute("DELETE FROM session_turns")
                    db.execute("DELETE FROM sessions")

    def get_or_create(self, session_id: str | None, user_id: str) -> Session:
        """Return an existing session or create a new one.

        If session_id is None, always creates a new session.
        If session_id refers to an unknown session, creates one with that id
        (allows clients to name their own sessions).
        If session_id belongs to a different user, silently creates a new
        session -- prevents cross-user session hijacking without leaking
        information about whose session the id belongs to.
        """
        with self._lock:
            if session_id is None:
                return self.create(user_id)
            existing = self.get(session_id)
            if existing is None:
                return self._new(session_id, user_id)
            if existing.user_id != user_id:
                return self.create(user_id)
            return existing


session_store = SessionStore()
