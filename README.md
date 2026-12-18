# DocMind

[![CI](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/ci.yml/badge.svg)](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/ci.yml) [![E2E](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/e2e.yml/badge.svg)](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/e2e.yml) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![Python](https://img.shields.io/badge/python-3.11+-blue.svg)

Upload a PDF, ask a question, get an answer that names the page it came from. Runs on your own machine: Ollama for the model, ChromaDB for the vectors, no API key.

Most RAG demos stop at "retrieve, then prompt." This one treats the document as hostile input and the answer as something a reader has to be able to check:

- **Page-level citations.** Every chunk keeps its 1-indexed page number from PyMuPDF through ChromaDB to the response; `/api/ask` returns `citations[].page_number` alongside the answer (`src/docmind/core/ingest.py`, `src/docmind/core/chat.py`).
- **Prompt injection defense.** Retrieved chunks are untrusted. Each is wrapped in `<DOCUMENT_CHUNK>` delimiters, six instruction patterns ("ignore previous instructions", "system prompt:", `<system>`...) are rewritten to `[FILTERED]` and logged, and the system prompt refuses instructions found inside chunks. Prior user turns in a session get the same treatment (`src/docmind/core/chat.py`).
- **Rate limiting and auth.** slowapi caps `/api/upload` at 10/min and `/api/ask` at 30/min per client IP. Every `/api/*` route except `/health` requires an HS256 JWT; passwords are bcrypt-hashed (`src/docmind/api/ask.py`, `src/docmind/api/upload.py`, `src/docmind/core/auth.py`).
- **Confidence score.** Each answer carries a weighted score (0.5 top-chunk similarity, 0.3 retrieval coverage, 0.2 LLM self-report) and a `low_confidence` flag below 0.4. If Ollama is down, the endpoint returns the cited passages instead of a 500.

## Evidence

| Claim | Check |
|---|---|
| 127 tests, all passing | `pytest -q` prints `127 passed` (Python 3.14.9, run 2026-12-04). Files under `tests/`: ask 14, auth 12, confidence 22, formats 8, hardening 6, health 2, ingest 6, page citation 6, rerank 9, retrieval 8, security 13, session 16, upload 5 |
| CI on every push and PR | `.github/workflows/ci.yml`: `ruff check` + `ruff format --check`, `pytest -v`, `pip-audit` |
| Browser E2E | `.github/workflows/e2e.yml` (manual dispatch): ChromaDB service + live API + Playwright, 2 specs in `web/e2e/upload-query.spec.ts` (login; upload PDF then ask) |
| Retrieval page hit | Page hit@5 is 17 of 20. Page hit@1 is 12 of 20. Retrieval only, on 44 pages. Details below |

## Page-citation eval

Measured 2026-12-04T10:22:24Z with `python evals/page_citation.py`. Page hit@5 is 17 of 20. Page hit@1 is 12 of 20. Rank fingerprint is 19230308697af112. The corpus has 44 pages and 124 chunks. A second run on the same machine produced the same hits and the same fingerprint.

This score is retrieval only. It does not score a generated answer. `ingest_pdf` chunked each eval PDF (500 characters, overlap 50), `store_chunks` embedded the chunks, and `retrieve_chunks` returned the top 5. A hit is a chunk whose file name and page number match the gold page. The embedding model was all-MiniLM-L6-v2. Ollama was not called. Re-ranking was off. ChromaDB was in-process (ephemeral), not a server on port 8000. The score process does not read a .env file and does not send a Hugging Face token. Hub requests are refused and the local all-MiniLM-L6-v2 cache is used.

The texts are public-domain excerpts. Gold pages are pages of the PDFs built for this eval, not pages of a historical printing. Each evidence string was checked against the extracted page text and appears on that page only. Sources and the runner are in `evals/`. The full per-question record is `evals/results/page_citation.json` (Python 3.14.9, sentence-transformers 6.3.0, chromadb 1.5.9).

Three questions reuse a distinctive phrase from the gold page. q03 asks for "the most common and durable source of factions." q04 asks for "no cure for the mischiefs of faction." q13 asks about "the judicial power of the United States." Those phrases are on the gold page, so the question sits closer to that page than a paraphrase would.

Five gold pages are one chunk because they are shorter than the 500-character chunk: q01, q12, q13, q14, and q15. Fourteen of the 44 pages are one chunk. The Gettysburg Address is a single page, so any chunk from that file is the gold page.

```bash
python evals/page_citation.py --check-only   # gold pages only, no model
python evals/page_citation.py                # writes evals/results/page_citation.json
```

## How to run

Everything runs locally. Two paths.

**Docker Compose** (API + ChromaDB + Ollama + React UI):

```bash
git clone https://github.com/SolomonSmith-dev/DocMind.git && cd DocMind
cp .env.example .env
docker compose up --build
docker compose exec ollama ollama pull llama3.2   # first run only
```

Open http://localhost:3000, sign in as `demo` / `demo1234` (hardcoded demo user in `src/docmind/core/auth.py`). Swagger lives at http://localhost:8000/docs.

**Without Docker** (macOS shown; same shape on Linux):

```bash
brew install libmagic ollama
ollama serve &
ollama pull llama3.2
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
chroma run --path ./chroma_data --port 8001 &          # optional, see note
DOCMIND_CHROMA_PORT=8001 uvicorn docmind.app:app --reload
cd web && npm install && npm run dev                   # UI at http://localhost:5173
```

If no ChromaDB server answers, the API logs a warning and falls back to an in-process ephemeral store, so you can try the pipeline with nothing but Ollama running. Data in that mode is gone on restart.

## Architecture

```
                         ┌─────────────┐
                         │   Client    │
                         └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │   FastAPI   │
                         │  (uvicorn)  │
                         └──┬───┬───┬──┘
                            │   │   │
              ┌─────────────┘   │   └─────────────┐
              │                 │                 │
     ┌────────▼─────┐  ┌───────▼───────┐  ┌──────▼──────┐
     │   Upload +   │  │   Semantic    │  │     LLM     │
     │  Ingestion   │  │    Search     │  │  Synthesis   │
     │              │  │              │  │              │
     │ • Validate   │  │ • Embed query│  │ • Build prompt│
     │ • Extract    │  │ • ChromaDB   │  │ • Inject ctx │
     │ • Chunk      │  │   top-k      │  │ • Call Ollama│
     │ • Embed      │  │ • Score +    │  │ • Map cites  │
     │ • Store      │  │   rank       │  │              │
     └──────┬───────┘  └───────┬──────┘  └──────┬──────┘
            │                  │                 │
     ┌──────▼──────────────────▼─────────────────▼──────┐
     │                    ChromaDB                       │
     │           (vector store + metadata)               │
     └───────────────────────────────────────────────────┘
```

Stack: Python 3.11, FastAPI, Pydantic v2, sentence-transformers (all-MiniLM-L6-v2, 384-dim), ChromaDB, Ollama, PyMuPDF, python-docx, python-magic, slowapi, PyJWT + bcrypt, structlog. React 18 + Vite frontend in `web/`. Optional cross-encoder re-ranking (`DOCMIND_ENABLE_RERANK=true`) and multi-turn sessions (`session_id` on `/api/ask`).

## API

All `/api/*` routes need `Authorization: Bearer <token>`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service status (no auth) |
| `POST` | `/api/auth/token` | Exchange username/password for a JWT (60 min) |
| `POST` | `/api/upload` | Upload a PDF, DOCX or TXT (multipart form, 25 MB max) |
| `GET` | `/api/documents` | List uploaded documents |
| `POST` | `/api/query` | Semantic search only. Returns ranked chunks with scores and page numbers |
| `POST` | `/api/ask` | Full Q&A. Returns cited answer, confidence, session id |

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","password":"demo1234"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -X POST http://localhost:8000/api/upload -H "Authorization: Bearer $TOKEN" -F "file=@document.pdf"

curl -X POST http://localhost:8000/api/ask -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"question": "What were the Q3 results?"}'
```

Response shape for `/api/ask`:

```json
{
  "answer": "According to the document, Q3 revenue was $10M (page 5).",
  "citations": [
    {"page_number": 5, "source_filename": "report.pdf", "text_snippet": "Revenue was $10M..."}
  ],
  "model": "llama3.2",
  "chunks_used": 3,
  "confidence": 0.78,
  "low_confidence": false,
  "session_id": "..."
}
```

## Development

```bash
pip install -e ".[dev]"
brew install libmagic        # macOS only, for python-magic
pytest -q                    # 127 tests
ruff check src/ tests/ evals/
ruff format --check src/ tests/ evals/
cd web && npm run test:e2e   # needs the API on :8000
```

## Security notes

- **Uploads**: magic-byte detection (not the Content-Type header), MIME allowlist, DOCX verified as a ZIP containing `word/document.xml`, 25 MB cap, filename sanitization, UUID storage paths (`src/docmind/core/security.py`).
- **Config**: everything via `DOCMIND_`-prefixed env vars; `.env` has been gitignored since the first commit. The app refuses to boot with the default JWT secret or default admin and demo passwords; set `DOCMIND_JWT_SECRET_KEY`, `DOCMIND_ADMIN_PASSWORD` and `DOCMIND_DEMO_PASSWORD`, or set `DOCMIND_ALLOW_INSECURE_DEFAULTS=true` for local dev only. `GET /api/documents` requires a token and returns only the caller's documents.
- **Audit ignores**: CI runs `pip-audit` with a list of ignored advisories that have no fixed release. Each has a reason in `.github/workflows/ci.yml`. Since 2026-12-16 that includes 4 orjson 3.13.0 advisories (PYSEC-2026-4403 to 4406); remove them when orjson ships a fix.
- **Known gaps**: in-memory user and session stores, so a restart logs everyone out. Rate limits are keyed by client IP. The injection filter is regex-based and will not catch everything; it raises the cost of an attack, it does not end it.

## Roadmap

Tracked in [open enhancement issues](https://github.com/SolomonSmith-dev/DocMind/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement).

## License

MIT
