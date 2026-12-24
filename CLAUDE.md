<!-- LifeOS-status: MAINTENANCE 2026-05-15 -->

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RAG-based document Q&A. Upload PDFs, ask questions, get cited answers with page references. Full pipeline: ingestion → embedding → vector search → LLM synthesis.

## Stack

Python 3.11, FastAPI, Pydantic v2, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Ollama, PyMuPDF, slowapi, structlog, Docker Compose.

## Architecture

```
src/docmind/
  app.py              # App factory — routers, middleware, CORS, rate limiting
  config.py           # Pydantic Settings, all config via DOCMIND_ env vars
  users.py            # SQLite user accounts (docmind.db), bcrypt hashes only
  cli.py              # `docmind create-user` (never imports app.py)
  logging.py          # structlog JSON setup
  middleware.py        # Request ID middleware
  api/
    health.py          # GET /health
    upload.py          # POST /api/upload, GET /api/documents
    query.py           # POST /api/query (semantic search)
    ask.py             # POST /api/ask (full RAG Q&A)
  core/
    security.py        # File validation: magic bytes, MIME, size, sanitization
    ingest.py          # PyMuPDF extraction + chunking with overlap
    embedding.py       # sentence-transformers model loading + encoding
    retrieval.py       # ChromaDB store/query with cosine similarity
    chat.py            # Prompt building, injection defense, Ollama calls
    cited_pages.py     # Cited pages read from the answer text
    db.py              # Opens docmind.db (the shared SQLite file)
    session.py         # Chat sessions in SQLite (cached, write-through)
    store.py           # Document metadata and chunks in SQLite
tests/                 # 219 pytest tests (127 more in field/tests/)
```

## Commands

- **Install:** `pip install -e ".[dev]"`
- **Tests:** `pytest -v`
- **Lint:** `ruff check src/ tests/`
- **Format:** `ruff format src/ tests/`
- **Docker:** `docker compose up --build`
- **Dev server:** `uvicorn docmind.app:app --reload`

## Environment

All config via `.env` with `DOCMIND_` prefix. Key vars: `DOCMIND_CHROMA_HOST`, `DOCMIND_OLLAMA_BASE_URL`, `DOCMIND_OLLAMA_MODEL`, `DOCMIND_JWT_SECRET_KEY`. There are no env passwords: add users with `docmind create-user`. An unknown `DOCMIND_` key in `.env` stops boot. Types: `mypy src/docmind` is clean; `pyproject.toml` overrides cover the frozen files.

## Rules

- No print() — use structlog
- No secrets in code — .env with DOCMIND_ prefix
- All endpoints validated with Pydantic models
- File uploads: magic bytes + MIME + size + filename sanitization
- Document chunks are untrusted — delimiter-wrapped before LLM injection

## ICM / Graphify

When `graphify-out/graph.json` exists, answer codebase questions with `graphify query "<q>"` (also `path` / `explain`) before grep or explore agents. Rebuild with `graphify update` after large structural changes. Dual Develop: Hermes-first product build; Cursor for git/PR/evals/parallel. No secrets in commits or docs. Ops spine: `~/Projects/personal-tech-ops`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for SolomonSmith-dev/DocMind (`gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five roles: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`, created lazily. See `docs/agents/domain.md`.
