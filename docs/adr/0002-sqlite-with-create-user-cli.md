---
status: proposed
---

# SQLite and a create-user CLI for users and document metadata

Users come from env-var passwords (one admin, one demo), and document metadata and sessions live in memory, so a restart loses them while ChromaDB keeps the vectors. We will store users, document metadata and sessions in one SQLite file through the stdlib `sqlite3` module, and add users with a `docmind create-user` command. There is no public sign-up.

## Considered Options

- **Postgres in Docker Compose**: rejected. It adds a server and a dependency, and DocMind is a single-node portfolio app.
- **Keep env-var users**: rejected. Credentials in env vars were already ruled out as a workaround, and they allow only fixed accounts.
- **Public sign-up page**: rejected for now. It needs abuse limits and adds work without a real user base.
