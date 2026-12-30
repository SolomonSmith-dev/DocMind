# DocMind

[![CI](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/ci.yml/badge.svg)](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/ci.yml) [![E2E](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/e2e.yml/badge.svg)](https://github.com/SolomonSmith-dev/DocMind/actions/workflows/e2e.yml) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![Python](https://img.shields.io/badge/python-3.12+-blue.svg)

## DocMind Field: Harbor Ridge

Not a RAG demo. A deployment. Harbor Ridge is a simulated property manager with 80 files in a shared drive: text PDFs, scans, Word leases, a rent-roll spreadsheet, exported emails, and two versions of the same pet policy. Six staff, three roles, one rule from the owner: tenant data does not leave the building. I took DocMind, my own document Q&A, and put it inside that setup, with their sign-in, their folder permissions, their hardware and their documents as they are. Dev split before and after: 11 of 20 answerable right on Run 0, 18 of 20 after the fixes. Frozen held-out split: 18 of 20 answerable right, 5 of 5 out-of-corpus questions refused, 0 of 5 held-out permission traps leaked (0 leaks across 180 role-question runs in the full leak gate), and every miss is listed with its cause. I do not pretend this customer is real. What I can show is the loop I would run with one: ask what they refuse to change, deploy into that, count the failures, and write the station down so the next person runs it without me. Available January 2027, remote or on site.

<!-- FIELD_EVIDENCE_START -->
| Metric | Run 0 (dev) | Final (dev) | Held-out (run once) |
| --- | --- | --- | --- |
| Page hit@5 | 11 of 20 (55%) | 19 of 20 (95%) | 19 of 20 (95%) |
| Page hit@5, scanned PDFs | 0 of 4 (0%) | 3 of 4 (75%) | 4 of 4 (100%) |
| Answer accuracy | 11 of 20 (55%) | 18 of 20 (90%) | 18 of 20 (90%) |
| Citation correctness | 8 of 11 (73%) | 16 of 18 (89%) | 16 of 18 (89%) |
| Refusal recall | 5 of 5 (100%) | 5 of 5 (100%) | 5 of 5 (100%) |
| False refusals | 8 of 20 (40%) | 1 of 20 (5%) | 1 of 20 (5%) |
| Stale-version traps correct | 2 of 3 (67%) | 3 of 3 (100%) | 3 of 3 (100%) |
| Permission traps leaked | 4 of 5 | 0 of 5 | 0 of 5 |
| p50 latency | 17,772 ms | 4,697 ms | 4,543 ms |
| p95 latency | 36,181 ms | 8,404 ms | 13,229 ms |
<!-- FIELD_EVIDENCE_END -->

The dev columns and the held-out column are different questions (q01 to q30 and q31 to q60). They are never pooled. The held-out split ran one time. The table is built from the 3 files in `field/eval/results/`: `python field/eval/check_readme_drift.py` fails when the two differ.

Review and limits:

- Human-reviewed gold questions: 0 of 60 so far. Solomon's read of 20 is a step in field/SOLOMON.md.
- No outside reader tested `field/handover/ONE-PAGER.md`. That test was skipped (decision D3, option B).
- 10 code limits from review are recorded in `field/handover/known-limits.md`. They are not fixed.
- Nothing has run on the server yet. The deploy, the doctor drills and the second-device sign-in are steps in `field/SOLOMON.md`.
- The Anthropic backend was never run with a paid call. Its tests use a fake `anthropic` module.

Where to look:

- [`field/eval/RESULTS.md`](field/eval/RESULTS.md): every run, every failed row and its cause class.
- [`field/eval/report.html`](field/eval/report.html): the same numbers as one static page.
- [`field/SEAMS.md`](field/SEAMS.md): the 11 changes to DocMind core code.
- [`field/handover/RUNBOOK.md`](field/handover/RUNBOOK.md): the 7 operator steps.
- [`field/handover/ONE-PAGER.md`](field/handover/ONE-PAGER.md): the guide for the office manager.
- [`field/handover/known-limits.md`](field/handover/known-limits.md): what is weak and what is not done.
- [`field/customer/`](field/customer/): the simulated customer, its constraints, roles and targets.

## DocMind, the product

Upload a PDF, ask a question, get an answer that names the page it came from. Runs on your own machine: Ollama for the model, ChromaDB for the vectors, no API key.

Most RAG demos stop at "retrieve, then prompt." This one treats the document as hostile input and the answer as something a reader has to be able to check:

- **Page-level citations.** Every chunk keeps its 1-indexed page number from PyMuPDF through ChromaDB to the response; `/api/ask` returns `citations[].page_number` alongside the answer (`src/docmind/core/ingest.py`, `src/docmind/core/chat.py`).
- **Prompt injection defense.** Retrieved chunks are untrusted. Each is wrapped in `<DOCUMENT_CHUNK>` delimiters, six instruction patterns ("ignore previous instructions", "system prompt:", `<system>`...) are rewritten to `[FILTERED]` and logged, and the system prompt refuses instructions found inside chunks. Prior user turns in a session get the same treatment (`src/docmind/core/chat.py`).
- **Rate limiting and auth.** slowapi caps `/api/upload` at 10/min and `/api/ask` at 30/min per client IP. Every `/api/*` route except `/health` requires an HS256 JWT; passwords are bcrypt-hashed (`src/docmind/api/ask.py`, `src/docmind/api/upload.py`, `src/docmind/core/auth.py`, `src/docmind/users.py`).
- **Confidence score.** Each answer carries a weighted score (0.5 top-chunk similarity, 0.3 retrieval coverage, 0.2 LLM self-report) and a `low_confidence` flag below 0.4. If Ollama is down, the endpoint returns the cited passages instead of a 500.

## Evidence

| Claim | Check |
|---|---|
| 346 tests, none failing | `pytest -q` prints `345 passed, 1 skipped, 2 deselected` (Python 3.12.16, run 2026-12-24). The skipped test is the seam audit: it runs only on a change set that edits `field/SEAMS.md`. The 2 deselected tests have the `heldout` mark. `pytest -q tests` prints `219 passed`; the other 127 tests are under `field/tests/`. Files under `tests/`: ask 17, auth 12, cited pages 35, confidence 22, formats 8, hardening 6, health 2, ingest 6, page citation 6, persistence 17, rerank 9, retrieval 8, security 13, session 16, stale env 2, upload 5, users 35 |
| CI on every push and PR | `.github/workflows/ci.yml`: `ruff check` + `ruff format --check`, `pytest -v`, `pip-audit` |
| Browser E2E | `.github/workflows/e2e.yml` (manual dispatch): ChromaDB service + live API + Playwright, 2 specs in `web/e2e/upload-query.spec.ts` (login; upload PDF then ask). A first step makes the user `demo` with `docmind create-user` |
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

Everything runs locally. Three paths.

**Docker Compose** (API + ChromaDB + Ollama + React UI):

```bash
git clone https://github.com/SolomonSmith-dev/DocMind.git && cd DocMind
cp .env.example .env
docker compose up --build
docker compose exec ollama ollama pull llama3.2   # first run only
docker compose exec api docmind create-user alice  # first run only: no user exists yet
```

Open http://localhost:3000 and sign in as the user you made. Swagger lives at http://localhost:8000/docs.

**Add a user.** There are no built-in accounts: nobody can sign in until you add a user. Run `docker compose exec api docmind create-user alice`. It asks for the password twice and does not echo it. In a script, pipe the password in: `printf '%s\n' "$PW" | docker compose exec -T api docmind create-user alice --password-stdin`. It refuses a name that exists. Users go in `docmind.db` in the folder that holds the upload folder (`/app/data`, the `docmind_data` volume), and only a bcrypt hash is stored. Without Docker, run `docmind create-user alice` from the folder where you start the server. The same file holds each user's document list and chat sessions, so a restart keeps them. Upgrading: the document list and sessions start empty once, and old files in the upload folder stay on disk. Delete `DOCMIND_ADMIN_PASSWORD` and `DOCMIND_DEMO_PASSWORD` from your `.env`: the app stops at boot and names any setting it no longer knows.

**Without Docker** (macOS shown; same shape on Linux):

```bash
brew install libmagic ollama
ollama serve &
ollama pull llama3.2
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
chroma run --path ./chroma_data --port 8001 &          # optional, see note
DOCMIND_CHROMA_PORT=8001 uvicorn docmind.app:app --reload
cd web && npm install && npm run dev                   # UI at http://localhost:5173
```

If no ChromaDB server answers, the API logs a warning and falls back to an in-process ephemeral store, so you can try the pipeline with nothing but Ollama running. Data in that mode is gone on restart.

**DocMind Field from a clean clone** (macOS, no Docker). Run each command from the repo root. Until pull request 59 is merged, the field code is on the branch `field/build`: run `git checkout field/build` right after the clone.

```bash
git clone https://github.com/SolomonSmith-dev/DocMind.git && cd DocMind
brew install libmagic tesseract ocrmypdf ghostscript
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12 or newer
pip install -e ".[dev,ocr]"                          # about 5 minutes, it gets torch
python field/corpus/make_corpus.py --seed 42
field-ingest --reset-collection --chroma-persist-dir field/.chroma_local --report /tmp/field-ingest-report.json
pytest -q
python field/eval/check_heldout_once.py
python field/eval/check_readme_drift.py
```

- These steps were checked on a clean clone with Python 3.14.10 (2026-12-21). They were not checked on Python 3.12. Only `pytest -q` was run on 3.12.16 (2026-12-23).
- `make_corpus.py` comes first because `field/corpus/files/` is not in git. It writes the 80 simulated files there and prints `Wrote 80 files`.
- `field-ingest` reads the 10 scans with OCR and fills a local store in `field/.chroma_local`, which git ignores. It prints many JSON log lines. Look for the line with `found=80 ocr_applied=10 deduped_skipped=4 superseded_flagged=6 failed=0 skipped_unsupported=0`. The first run gets the `all-MiniLM-L6-v2` embedding model from Hugging Face.
- `--report /tmp/field-ingest-report.json` keeps the committed `field/ingest-report.json` as it is. Each ingest report has a new run time, and a test compares `field/eval/report.html` with the committed file.
- `pytest -q` runs `tests/` and `field/tests/` and prints `345 passed, 1 skipped, 2 deselected`. It needs no Ollama.
- The two checks print `HELDOUT_ONCE_OK` and `README_DRIFT_OK`.

The dev eval needs Ollama with the model `qwen3:14b` (`ollama pull qwen3:14b`):

```bash
python field/eval/run.py --mode field --split dev --backend ollama --chroma-persist-dir field/.chroma_local --output /tmp/field-dev-rerun.json
```

It prints a line that starts with `FIELD_OK`. It is the final dev command of `field/eval/RESULTS.md` with a different `--output`, so the committed `final_dev.json` stays as it is. The model is not seeded, so a count can differ by a row from that file.

Never run the held-out split again: no `--split heldout`, no `--allow-heldout-once`, no `pytest -m heldout`. It ran one time. `check_heldout_once.py` fails when `heldout.json` is in a second commit.

To read the eval report, open `field/eval/report.html` in a browser (on macOS: `open field/eval/report.html`). It is one static file with local fonts.

**DocMind Field on one Mac (local demo).** The live screens with sign-in, with no server and no Tailscale. It needs a running Docker with Compose (Colima works) and Ollama with `qwen3:14b` on the same Mac.

```bash
sh field/deploy/local/demo.sh up     # the first run builds the images and loads the 80 files
sh field/deploy/local/demo.sh down   # stop; the index and the users stay
```

Then open http://localhost:8080 and sign in as `maya.chen` (managers), `devon.brooks` (leasing) or `carlos.vega` (maintenance). The passwords are in `field/deploy/local/demo.env`. They are demo values, they are public, and they are for this local stack only. The only host port is `127.0.0.1:8080`. Never use this mode on a server: the server path is the next line.

The server deploy with Docker is in [`field/handover/RUNBOOK.md`](field/handover/RUNBOOK.md).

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

Stack: Python 3.12, FastAPI, Pydantic v2, sentence-transformers (all-MiniLM-L6-v2, 384-dim), ChromaDB, Ollama, PyMuPDF, python-docx, python-magic, slowapi, PyJWT + bcrypt, structlog. React 18 + Vite frontend in `web/`. Optional cross-encoder re-ranking (`DOCMIND_ENABLE_RERANK=true`) and multi-turn sessions (`session_id` on `/api/ask`).

## API

All `/api/*` routes need `Authorization: Bearer <token>`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service status (no auth) |
| `POST` | `/api/auth/token` | Exchange username/password for a JWT (60 min) |
| `POST` | `/api/upload` | Upload a PDF, DOCX or TXT (multipart form, 25 MB max) |
| `GET` | `/api/documents` | List uploaded documents |
| `POST` | `/api/query` | Semantic search only. Returns ranked chunks with scores and page numbers |
| `POST` | `/api/ask` | Full Q&A. Returns the answer, its Cited pages, the Sources, confidence, session id |

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"<the password you set with create-user>"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -X POST http://localhost:8000/api/upload -H "Authorization: Bearer $TOKEN" -F "file=@document.pdf"

curl -X POST http://localhost:8000/api/ask -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"question": "What were the Q3 results?"}'
```

Response shape for `/api/ask`:

```json
{
  "answer": "According to the document, Q3 revenue was $10M (page 5).",
  "sources": [
    {"page_number": 5, "source_filename": "report.pdf", "text_snippet": "Revenue was $10M..."}
  ],
  "citations": [
    {"page_number": 5, "source_filename": "report.pdf"}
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
pytest -q                    # 346 tests: 219 in tests/, 127 in field/tests/
ruff check src/ tests/ evals/ field/
ruff format --check src/ tests/ evals/ field/
cd web && npm run test:e2e   # needs the API on :8000
```

## Security notes

- **Uploads**: magic-byte detection (not the Content-Type header), MIME allowlist, DOCX verified as a ZIP containing `word/document.xml`, 25 MB cap, filename sanitization, UUID storage paths (`src/docmind/core/security.py`).
- **Config**: everything via `DOCMIND_`-prefixed env vars; `.env` has been gitignored since the first commit. The app refuses to boot with the default JWT secret; set `DOCMIND_JWT_SECRET_KEY`, or set `DOCMIND_ALLOW_INSECURE_DEFAULTS=true` for local dev only. `GET /api/documents` requires a token and returns only the caller's documents.
- **Audit ignores**: CI runs `pip-audit` with a list of ignored advisories that have no fixed release. Each has a reason in `.github/workflows/ci.yml`. Since 2026-12-16 that includes 4 orjson 3.13.0 advisories (PYSEC-2026-4403 to 4406); remove them when orjson ships a fix.
- **Known gaps**: SQLite holds users, documents and sessions in one file; use one API worker, because a session cached in one worker can miss a turn written by another. Rate limits are keyed by client IP. The injection filter is regex-based and will not catch everything; it raises the cost of an attack, it does not end it.

## Roadmap

Tracked in [open enhancement issues](https://github.com/SolomonSmith-dev/DocMind/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement).

## License

MIT
