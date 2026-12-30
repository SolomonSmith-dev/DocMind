---
status: accepted
---

# SQLite and a create-user CLI for users and document metadata

Users come from env-var passwords (one admin, one demo), and document metadata and sessions live in memory, so a restart loses them while ChromaDB keeps the vectors. We will store users, document metadata and sessions in one SQLite file through the stdlib `sqlite3` module, and add users with a `docmind create-user` command. There is no public sign-up.

## Progress

Users are done: `src/docmind/users.py` and `docmind create-user`. The env-var `admin` and `demo` accounts are still a login fallback. Document metadata and sessions are still in memory. Both of those steps change files that the held-out gate freezes (`src/docmind/config.py`, `src/docmind/core/`), so they wait for the gate decision.

## Considered Options

- **Postgres in Docker Compose**: rejected. It adds a server and a dependency, and DocMind is a single-node portfolio app.
- **Keep env-var users**: rejected. Credentials in env vars were already ruled out as a workaround, and they allow only fixed accounts.
- **Public sign-up page**: rejected for now. It needs abuse limits and adds work without a real user base.
