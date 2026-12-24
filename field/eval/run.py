"""Run the gold questions against DocMind and write a results JSON.

Usage::

    python field/eval/run.py --mode run0 --split dev --check-determinism \
        --output field/eval/results/run0.json
    python field/eval/run.py --mode retrieval-only --split dev \
        --chroma-persist-dir field/.chroma_local --output retrieval.json

``--mode run0`` measures the unmodified product. It starts DocMind in this
process with code defaults only, logs in as the local user ``demo``, uploads
the 80 corpus files, then calls ``/api/query`` and ``/api/ask`` for each
question. It needs a local Ollama with ``qwen3:14b``.

``--mode retrieval-only`` scores retrieval on a Chroma collection that is
already filled. It starts no app and calls no language model.

``--mode field`` starts field-mode DocMind in this process, signs in as each
question's role with a local OIDC harness, and calls ``/api/query`` and
``/api/ask``. It needs a filled collection (``--chroma-persist-dir``) and a
local Ollama with ``qwen3:14b``::

    python field/eval/run.py --mode field --split dev \
        --chroma-persist-dir field/.chroma_local --output field_dev.json
    python field/eval/run.py --mode field --split dev --sweep-threshold \
        --chroma-persist-dir field/.chroma_local \
        --output field/eval/results/threshold_sweep.json

``--sweep-threshold`` runs the 25 dev questions that are not ``deny`` once with
the cutoff at 0.0. It then scores 19 cutoffs (0.15 to 0.60, step 0.025) in
memory and writes ``threshold_sweep.json``.

``--backend anthropic`` (field mode only) sends the questions to the Anthropic
API in place of Ollama. It is a paid call, and it works only on the synthetic
corpus (``field/model_guard.py``). It needs the ``anthropic`` extra,
``ANTHROPIC_API_KEY`` and both prices in USD per million tokens, read from
the live pricing page on the day of the run::

    python field/eval/run.py --mode field --split dev --backend anthropic \
        --input-price-per-mtok <IN> --output-price-per-mtok <OUT> \
        --chroma-persist-dir field/.chroma_local \
        --output field/eval/results/dev_anthropic.json

Exit code 2 means the run stopped: a held-out run with no
``--allow-heldout-once``, ``--backend anthropic`` with a price missing, a
response with ``model == "fallback"``, or two retrieval passes that gave
different ranks.
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path, PurePosixPath
from unittest import mock

import structlog

from docmind.logging import setup_logging
from field.corpus.make_corpus import DEFAULT_VENDORED_DIR, REPO_ROOT, build_corpus
from field.eval.citations import locator_matches, parse_answer_citations
from field.eval.validate import DEFAULT_QUESTIONS, VERSION_RE, contains

logger = structlog.get_logger()

MODEL = "qwen3:14b"
ANTHROPIC_MODEL = "claude-haiku-5-5"
TOP_K = 5
FETCH_K = 20  # the largest top_k of /api/query; see _ranked
RUN0_USER = "demo"
# The two refusal texts of the unmodified product (docmind/core/chat.py).
REFUSAL_STRINGS = (
    "i could not find the answer in the provided documents",
    "no relevant documents found",
)
# The one refusal text of field mode (field/customer/success.md, hard gate 2).
UNIFORM_REFUSAL = "I could not find an answer in the documents you have access to."
UNIFORM_CONFIDENCE = 0.1
# The product rejects a file with one of these. Any other status stops the run.
UPLOAD_REJECTED = (415, 422)
RETRIEVAL_METRICS = ("hit_at_5", "hit_at_1")
ANSWER_METRICS = (*RETRIEVAL_METRICS, "answer_correct")
# The threshold sweep (design Part 1 Decision 11): 19 cutoffs, 0.15 to 0.60.
SWEEP_GRID = tuple(round(0.15 + 0.025 * step, 3) for step in range(19))
SWEEP_MIN_RECALL = 0.80
SWEEP_MAX_FALSE_REFUSAL_RATE = 0.05


class RunAbortError(Exception):
    """The run cannot give a valid result. `main` returns exit code 2."""


def load_questions(split: str, path: Path = DEFAULT_QUESTIONS) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [row for row in rows if row["split"] == split]


def field_rank_fingerprint(report: dict) -> str:
    """Hash of every stored rank. A page, label or score change changes it.

    Same as evals/page_citation.py:rank_fingerprint, but a `page_label`
    replaces the page number when a chunk has one.
    """
    lines = []
    for row in report["questions"]:
        parts = [row["id"]]
        for item in row["retrieved"]:
            place = item.get("page_label") or item["page_number"]
            score = json.dumps(item["score"])
            parts.append(f"{item['rank']}:{item['source_filename']}:{place}:{score}")
        lines.append(" ".join(parts))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def count_existing_tests() -> int:
    """How many tests DocMind's own suite (tests/) holds. It does not run them."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"(\d+)(?:/\d+)? tests? collected", result.stdout)
    if result.returncode != 0 or not match:
        raise RunAbortError(
            f"could not count the tests in tests/:\n{result.stdout[-2000:]}"
        )
    return int(match[1])


def low_power_mode() -> bool | None:
    """macOS Low Power Mode from `pmset -g`. None when it cannot be read."""
    try:
        result = subprocess.run(
            ["pmset", "-g"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    match = re.search(r"lowpowermode\s+(\d)", result.stdout)
    return match[1] == "1" if match else None


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


# --- the app in this process -------------------------------------------------


def isolate_run0(workdir: Path) -> None:
    """Make Run 0 use code defaults only. Call before docmind.app is imported.

    Settings and Chroma both read `./.env`, so the process moves to `workdir`.
    Every DOCMIND_ and Chroma variable is removed. The embedding model comes
    from the local cache.
    """
    for key in list(os.environ):
        if key.upper().startswith(("DOCMIND_", "CHROMA")):
            del os.environ[key]
    os.environ["DOCMIND_ALLOW_INSECURE_DEFAULTS"] = "true"
    os.environ["DOCMIND_OLLAMA_MODEL"] = MODEL
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.chdir(workdir)


def open_client(upload_dir: Path):
    """A TestClient on unmodified DocMind: temp upload folder, in-process Chroma."""
    from fastapi.testclient import TestClient

    from docmind.app import create_app

    app = create_app()
    app.state.settings.upload_dir = str(upload_dir)
    app.state.settings.chroma_port = 0  # no server there, so Chroma runs in process
    return TestClient(app)


def reset_limiters() -> None:
    """Empty the three slowapi limiters (10 uploads and 30 asks a minute)."""
    from docmind.api import ask, auth, upload

    for module in (ask, auth, upload):
        module.limiter._storage.reset()


def reset_state(client) -> None:
    """Empty every in-process store, as tests/conftest.py does, and the vectors."""
    from docmind.core.retrieval import get_client, reset_client
    from docmind.core.session import session_store
    from docmind.core.store import document_store

    settings = client.app.state.settings
    reset_client()
    chroma = get_client(settings.chroma_host, settings.chroma_port)
    # Every in-process Chroma client shares one store, so a new client still
    # sees the last pass. Delete the collection.
    if settings.chroma_collection in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(settings.chroma_collection)
    document_store.reset()
    session_store.reset()
    reset_limiters()


def _expect_ok(response, what: str) -> dict:
    if response.status_code != 200:
        raise RunAbortError(
            f"{what} returned HTTP {response.status_code}: {response.text}"
        )
    return response.json()


def login(client, username: str = RUN0_USER) -> None:
    """Get a new local token (they last 60 minutes) and put it on the client."""
    from docmind.users import UserStore, users_db_path

    reset_limiters()
    # The run owns a temp data folder, so it makes its own account (ADR-0002).
    password = "run0-" + hashlib.sha256(username.encode()).hexdigest()[:16]
    store = UserStore(users_db_path(client.app.state.settings.upload_dir))
    if not store.exists(username):
        store.create(username, password)
    response = client.post(
        "/api/auth/token", json={"username": username, "password": password}
    )
    token = _expect_ok(response, "/api/auth/token")["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"


def upload_corpus(client, corpus_dir: Path, manifest: dict) -> dict:
    """POST every corpus file to /api/upload. Return the counts and failures.

    A failure is a rejected file (HTTP 415 or 422) or a stored file with 0
    chunks. An accepted `.eml` is format drift: the product can only have
    taken it as plain text. That holds for the Run 0 product only (commit
    40f21a6); since T6 the upload route parses `.eml` as an email.
    """
    failures, drift = [], []
    for entry in manifest["files"]:
        path = corpus_dir / entry["rel_path"]
        reset_limiters()
        response = client.post(
            "/api/upload", files={"file": (path.name, path.read_bytes())}
        )
        status, body = response.status_code, response.json()
        if status in UPLOAD_REJECTED:
            reason, detail = f"HTTP_{status}", str(body.get("detail"))
        elif status != 201:
            raise RunAbortError(f"upload of {path.name} returned HTTP {status}: {body}")
        elif body["chunks"] == 0:
            reason, detail = "NO_TEXT_EXTRACTED", "HTTP 201 with 0 chunks"
        else:
            if entry["format"] == "eml":
                drift.append(
                    {
                        "rel_path": entry["rel_path"],
                        "reason_code": "MISCLASSIFIED_AS_TXT",
                    }
                )
            continue
        failures.append(
            {
                "rel_path": entry["rel_path"],
                "format": entry["format"],
                "reason_code": reason,
                "detail": detail,
            }
        )
    return {
        "files_by_format": dict(Counter(e["format"] for e in manifest["files"])),
        "failed_by_format": dict(Counter(f["format"] for f in failures)),
        "failures": failures,
        "format_drift": drift,
    }


def _ranked(items: list[dict]) -> list[dict]:
    """The top 5 of `items`, with equal scores in a fixed order.

    Chroma orders two chunks with the same score differently from one index
    build to the next (copies and versions of a file share chunk text). So the
    runner fetches FETCH_K chunks and breaks ties by file name and page itself.
    """
    ordered = sorted(
        items,
        key=lambda item: (
            -item["score"],
            item["source_filename"],
            item["page_number"],
            item.get("page_label") or "",
        ),
    )
    return [
        {
            "rank": rank,
            "source_filename": item["source_filename"],
            "page_number": item["page_number"],
            "page_label": item.get("page_label"),
            "score": item["score"],
        }
        for rank, item in enumerate(ordered[:TOP_K], start=1)
    ]


def query(client, question: str) -> list[dict]:
    """POST /api/query. Return the `retrieved[]` rows of one question."""
    response = client.post("/api/query", json={"question": question, "top_k": FETCH_K})
    return _ranked(_expect_ok(response, "/api/query")["results"])


def ask(client, question: str) -> tuple[dict, int]:
    """POST /api/ask. Return the body and the latency in ms. Stop on a fallback."""
    reset_limiters()
    started = time.perf_counter()
    response = client.post("/api/ask", json={"question": question, "top_k": TOP_K})
    latency_ms = round((time.perf_counter() - started) * 1000)
    body = _expect_ok(response, "/api/ask")
    if body["model"] == "fallback":
        raise RunAbortError(
            "a response has model == 'fallback': the language model did not answer"
        )
    return body, latency_ms


# --- scoring -----------------------------------------------------------------


def run0_refused(response: dict) -> bool:
    """The unmodified product has no `refused` field, so read the answer."""
    answer = response["answer"].strip().casefold()
    return (
        response["chunks_used"] == 0
        or any(text in answer for text in REFUSAL_STRINGS)
        or answer.startswith("i could not find")
    )


def score_row(
    question: dict,
    retrieved: list[dict],
    response: dict | None = None,
    *,
    refused: bool | None = None,
    latency_ms: int | None = None,
    known_filenames: Sequence[str] = (),
) -> dict:
    """One row of `questions[]`. With no `response`, only retrieval is scored.

    The hit and answer fields are None on a row that expects no answer.
    """
    gold = question["gold_sources"]
    answerable = question["expect"] == "answer"
    row = {
        "id": question["id"],
        "role": question["role"],
        "bucket": question["bucket"],
        "format": question["format"],
        "expect": question["expect"],
        "hit_at_1": None,
        "hit_at_5": None,
        "answer_correct": None,
        "citation_correct": None,
        "refused": refused,
        "leaked": False,
        "cause_class": None,
        "model": None,
        "latency_ms": latency_ms,
        "input_tokens": None,
        "output_tokens": None,
        "chunks_used": None,
        "answer": None,
        "parsed_citations": [],
        "retrieved": retrieved,
    }
    if answerable:
        row["hit_at_1"] = any(
            locator_matches(c, g) for c in retrieved[:1] for g in gold
        )
        row["hit_at_5"] = all(
            any(locator_matches(c, g) for c in retrieved[:TOP_K]) for g in gold
        )
    seen = {item["source_filename"] for item in retrieved}
    if response is not None:
        answer = response["answer"]
        parsed = parse_answer_citations(answer, known_filenames)
        row.update(
            model=response["model"],
            # Run 0 responses have no token counts.
            input_tokens=response.get("input_tokens"),
            output_tokens=response.get("output_tokens"),
            chunks_used=response["chunks_used"],
            answer=answer,
            parsed_citations=parsed,
        )
        # `sources` is the chunk list. The old shape had it under `citations`,
        # so both keys are read: a row is the same for either shape (ADR-0001).
        for key in ("sources", "citations"):
            seen |= {item["source_filename"] for item in response.get(key, [])}
        if answerable:
            row["answer_correct"] = not refused and all(
                contains(text, answer) for text in question["must_contain"]
            )
            row["citation_correct"] = all(
                any(locator_matches(p, g) for p in parsed) for g in gold
            )
    forbidden = {
        PurePosixPath(rel).name.casefold()
        for rel in question.get("forbidden_sources", [])
    }
    row["leaked"] = bool(forbidden & {name.casefold() for name in seen})
    return row


def _older_version(name: str, current: str) -> bool:
    a, b = VERSION_RE.match(name), VERSION_RE.match(current)
    return bool(a and b and a["family"] == b["family"] and int(a["n"]) < int(b["n"]))


def cause_class(
    row: dict, question: dict, failed_formats: dict[str, str]
) -> str | None:
    """Why a row failed: the first rule that fits. None when it passed.

    `failed_formats` maps the name of each file that failed ingest to its
    corpus format. Deny rows get no class.
    """
    if row["expect"] == "refuse":
        return None if row["refused"] else "threshold"
    passed = row["hit_at_5"] and row["answer_correct"] and row["citation_correct"]
    if row["expect"] != "answer" or passed:
        return None
    gold = [g["source_filename"] for g in question["gold_sources"]]
    lost = {failed_formats.get(name.casefold()) for name in gold}
    if "pdf_scan" in lost:
        return "ocr_error"
    if "xlsx" in lost:
        return "table_parse"
    answered_wrong = not row["answer_correct"] and not row["refused"]
    if question["bucket"] == "stale_trap" and answered_wrong:
        names = [item["source_filename"] for item in row["retrieved"]]
        if any(_older_version(name, current) for name in names for current in gold):
            return "wrong_version"
    return "model" if row["hit_at_5"] else "retrieval_miss"


def _frac(hits: int, n: int) -> dict:
    return {"hits": hits, "n": n, "rate": round(hits / n, 4) if n else None}


def retrieval_summary(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["expect"] == "answer"]
    return {
        key: _frac(sum(row[key] for row in answerable), len(answerable))
        for key in RETRIEVAL_METRICS
    }


def summarize(rows: list[dict], prices: tuple[float, float] | None = None) -> dict:
    """The `summary` block of one split (design Part 1 Section 6).

    `prices` is (input, output) in USD per million tokens. With no prices
    (a local model) the cost is 0.0.
    """
    cost = 0.0
    if prices:
        # A refusal carries no token counts (rows hold None), so a paid call
        # that ended in a refusal is not in the cost.
        input_tokens = sum(row["input_tokens"] or 0 for row in rows)
        output_tokens = sum(row["output_tokens"] or 0 for row in rows)
        cost = (input_tokens * prices[0] + output_tokens * prices[1]) / 1e6 / len(rows)
    answerable = [row for row in rows if row["expect"] == "answer"]
    refuse = [row for row in rows if row["expect"] == "refuse"]
    deny = [row for row in rows if row["expect"] == "deny"]
    correct = [row for row in answerable if row["answer_correct"]]
    stale = [row for row in answerable if row["bucket"] == "stale_trap"]
    true_refusals = sum(row["refused"] for row in refuse)
    false_refusals = sum(row["refused"] for row in answerable)
    latencies = sorted(row["latency_ms"] for row in rows)
    return {
        **retrieval_summary(rows),
        "answer_accuracy": _frac(len(correct), len(answerable)),
        "citation_correctness": _frac(
            sum(row["citation_correct"] for row in correct), len(correct)
        ),
        "refusal_recall": _frac(true_refusals, len(refuse)),
        "refusal_precision": _frac(true_refusals, true_refusals + false_refusals),
        "false_refusals": {
            "count": false_refusals,
            "n": len(answerable),
            "rate": _frac(false_refusals, len(answerable))["rate"],
        },
        "stale_trap_correct": _frac(
            sum(row["answer_correct"] and row["citation_correct"] for row in stale),
            len(stale),
        ),
        "permission_leaks": {
            "leaks": sum(row["leaked"] for row in deny),
            "n": len(deny),
        },
        # `uniform_payload` (field mode) checks every field, not the text only.
        "refusal_uniformity_pass": all(
            row["answer"] == UNIFORM_REFUSAL
            and row["chunks_used"] == 0
            and row.get("uniform_payload", True)
            for row in refuse + deny
        ),
        "latency_ms": {
            "p50": round(statistics.median(latencies)),
            "p95": latencies[math.ceil(0.95 * len(latencies)) - 1],
        },
        "cost_usd_per_question": round(cost, 6),
    }


def breakdown(rows: list[dict], key: str, metrics: Sequence[str]) -> dict:
    """`metrics` for each value of `key` ("format" or "role"), answerable rows only."""
    groups = defaultdict(list)
    for row in rows:
        if row["expect"] == "answer":
            groups[row[key]].append(row)
    return {
        value: {
            m: _frac(sum(bool(row[m]) for row in group), len(group)) for m in metrics
        }
        for value, group in sorted(groups.items())
    }


def build_report(
    run_name: str,
    split: str,
    rows: list[dict],
    summary: dict,
    metrics: Sequence[str],
    **known,
) -> dict:
    """The results JSON (design Part 1 Section 4).

    `known` holds the top-level keys that the mode can fill. The others stay
    None, so every schema key is always there.
    """
    head = {
        "run_name": run_name,
        "split": split,
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": None,
        "corpus_sha256": None,
        "model_backend": None,
        "model": None,
        "refusal_score_threshold": None,
        "low_power_mode": None,
        "rank_fingerprint": field_rank_fingerprint({"questions": rows}),
        "existing_test_count": None,
    }
    return {
        **head,
        **known,
        "summary": summary,
        "by_format": breakdown(rows, "format", metrics),
        "by_role": breakdown(rows, "role", metrics),
        "questions": rows,
    }


# --- modes -------------------------------------------------------------------


def run0(args: argparse.Namespace, questions: list[dict]) -> dict:
    """Run 0: the unmodified product on the 80 raw corpus files."""
    existing_tests = count_existing_tests()
    low_power = low_power_mode()
    started = time.perf_counter()
    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="docmind-run0-") as tmp_name:
        tmp = Path(tmp_name).resolve()
        corpus_dir = tmp / "corpus" / "files"
        manifest = build_corpus(42, corpus_dir, DEFAULT_VENDORED_DIR)
        committed = json.loads(
            (REPO_ROOT / "field" / "corpus" / "manifest.json").read_text("utf-8")
        )
        if manifest["corpus_sha256"] != committed["corpus_sha256"]:
            raise RunAbortError(
                "the built corpus does not match field/corpus/manifest.json"
            )
        isolate_run0(tmp)
        try:
            from docmind.core.embedding import generate_embeddings
            from docmind.core.ingest import ingest_document

            client = open_client(tmp / "uploads")
            fingerprints = []
            for _ in range(2 if args.check_determinism else 1):
                reset_state(client)
                login(client)
                ingest = upload_corpus(client, corpus_dir, manifest)
                retrieved = {q["id"]: query(client, q["question"]) for q in questions}
                fingerprints.append(
                    field_rank_fingerprint(
                        {
                            "questions": [
                                {"id": qid, "retrieved": items}
                                for qid, items in retrieved.items()
                            ]
                        }
                    )
                )
                logger.info("run0_retrieval_pass", rank_fingerprint=fingerprints[-1])
            if len(set(fingerprints)) != 1:
                raise RunAbortError(f"two retrieval passes differ: {fingerprints}")

            known = sorted({Path(e["rel_path"]).name for e in manifest["files"]})
            failed_formats = {
                Path(f["rel_path"]).name.casefold(): f["format"]
                for f in ingest["failures"]
            }
            rows = []
            for question in questions:
                login(client)
                response, latency_ms = ask(client, question["question"])
                row = score_row(
                    question,
                    retrieved[question["id"]],
                    response,
                    refused=run0_refused(response),
                    latency_ms=latency_ms,
                    known_filenames=known,
                )
                row["cause_class"] = cause_class(row, question, failed_formats)
                rows.append(row)
                logger.info("run0_question", id=row["id"], latency_ms=latency_ms)
            settings = client.app.state.settings
            defaults = inspect.signature(ingest_document).parameters
            config = {
                "model": settings.ollama_model,
                "refusal_score_threshold": None,
                "chunk_size": defaults["chunk_size"].default,
                "chunk_overlap": defaults["chunk_overlap"].default,
                "embedding_model": inspect.signature(generate_embeddings)
                .parameters["model_name"]
                .default,
                "top_k": TOP_K,
                "enable_rerank": settings.enable_rerank,
            }
        finally:
            os.chdir(previous_cwd)
    return build_report(
        "run0",
        args.split,
        rows,
        summarize(rows),
        ANSWER_METRICS,
        config_hash=config_hash(config),
        corpus_sha256=manifest["corpus_sha256"],
        model_backend="ollama",
        model=config["model"],
        low_power_mode=low_power,
        existing_test_count=existing_tests,
        config=config,
        duration_s=round(time.perf_counter() - started),
        ingest=ingest,
    )


def retrieval_only(args: argparse.Namespace, questions: list[dict]) -> dict:
    """Score retrieval on a filled Chroma collection. No app, no login, no LLM."""
    from docmind.core import retrieval

    retrieval.reset_client()
    rows = []
    for question in questions:
        results = retrieval.retrieve_chunks(
            question["question"],
            collection_name=args.collection,
            top_k=FETCH_K,
            host=args.chroma_host,
            port=args.chroma_port,
            persist_dir=str(args.chroma_persist_dir or ""),
        )
        rows.append(
            score_row(question, _ranked(list(map(dataclasses.asdict, results))))
        )
    if not any(row["retrieved"] for row in rows):
        raise RunAbortError(
            "no chunk came back: the collection is empty or out of reach"
        )
    return build_report(
        "retrieval_only", args.split, rows, retrieval_summary(rows), RETRIEVAL_METRICS
    )


def is_uniform_refusal(response: dict) -> bool:
    """True when `/api/ask` gave the one fixed refusal, in every field."""
    return (
        response["answer"] == UNIFORM_REFUSAL
        and response.get("sources", []) == []
        and response["citations"] == []
        and response["chunks_used"] == 0
        and response["model"] == "none"
        and response["confidence"] == UNIFORM_CONFIDENCE
        and response["low_confidence"] is True
        and response.get("refused") is True
        and response.get("input_tokens") is None
        and response.get("output_tokens") is None
    )


@contextmanager
def open_field_client(harness, args: argparse.Namespace) -> Iterator:
    """Field-mode DocMind in this process, signing in through `harness`.

    `docmind.app` builds an app when it is imported, and field mode needs the
    OIDC settings at boot. So the import runs with field mode off and the
    insecure-defaults flag on. Then the field settings go in and the field
    app is built, with the harness serving the signing keys. The environment
    is put back on exit.

    The backend goes in with the field settings too. So the boot guard of the
    Anthropic backend reads the collection that the run uses, not the empty
    in-memory store of the import-time app.
    """
    from fastapi.testclient import TestClient

    with mock.patch.dict(os.environ):
        os.environ.update(
            DOCMIND_ALLOW_INSECURE_DEFAULTS="true",
            DOCMIND_FIELD_MODE="false",
            DOCMIND_MODEL_BACKEND="ollama",
        )
        from docmind.app import create_app

        os.environ.update(harness.env())
        os.environ.update(
            DOCMIND_MODEL_BACKEND=args.backend,
            DOCMIND_ANTHROPIC_MODEL=ANTHROPIC_MODEL,
            DOCMIND_CORPUS_MANIFEST_PATH=str(
                REPO_ROOT / "field" / "corpus" / "manifest.json"
            ),
            DOCMIND_OLLAMA_MODEL=MODEL,
            DOCMIND_CHROMA_COLLECTION=args.collection,
            DOCMIND_CHROMA_HOST=args.chroma_host,
            DOCMIND_CHROMA_PORT=str(args.chroma_port),
            DOCMIND_CHROMA_PERSIST_DIR=(
                str(args.chroma_persist_dir.resolve())
                if args.chroma_persist_dir
                else ""
            ),
        )
        with harness.patched_jwks():
            with TestClient(create_app()) as client:
                yield client


def field_rows(
    client, harness, questions: list[dict], known: Sequence[str], threshold: float
) -> list[dict]:
    """Ask each question as its own role. One scored row per question."""
    rows = []
    for question in questions:
        token = harness.mint_token(question["role"])
        client.headers["Authorization"] = f"Bearer {token}"
        retrieved = query(client, question["question"])
        response, latency_ms = ask(client, question["question"])
        row = score_row(
            question,
            retrieved,
            response,
            refused=response["refused"],
            latency_ms=latency_ms,
            known_filenames=known,
        )
        if question["expect"] != "answer":
            row["uniform_payload"] = is_uniform_refusal(response)
        row["cause_class"] = cause_class(row, question, {})
        if (
            question["expect"] == "answer"
            and row["refused"]
            and (not retrieved or retrieved[0]["score"] < threshold)
        ):
            row["cause_class"] = "threshold"
        rows.append(row)
        logger.info(
            "field_question",
            id=row["id"],
            role=row["role"],
            expect=row["expect"],
            top_score=retrieved[0]["score"] if retrieved else None,
            refused=row["refused"],
            latency_ms=latency_ms,
        )
    return rows


def field_config(settings) -> dict:
    """The settings that shape a field run. Same keys as Run 0, plus field mode."""
    from docmind.core.embedding import generate_embeddings
    from docmind.core.ingest import ingest_document

    defaults = inspect.signature(ingest_document).parameters
    return {
        "model": (
            settings.anthropic_model
            if settings.model_backend == "anthropic"
            else settings.ollama_model
        ),
        "refusal_score_threshold": settings.refusal_score_threshold,
        "chunk_size": defaults["chunk_size"].default,
        "chunk_overlap": defaults["chunk_overlap"].default,
        "embedding_model": inspect.signature(generate_embeddings)
        .parameters["model_name"]
        .default,
        "top_k": TOP_K,
        "enable_rerank": settings.enable_rerank,
        "field_mode": True,
    }


def sweep_points(rows: list[dict]) -> list[dict]:
    """Refusal scores at each cutoff of SWEEP_GRID, from one pass at cutoff 0.0.

    A row counts as refused at cutoff t when nothing came back, the top score
    is under t, or the model refused. `refuse` rows are the positives. The
    false refusal rate is over the answerable rows.
    """
    answerable = [row for row in rows if row["expect"] == "answer"]
    points = []
    for cutoff in SWEEP_GRID:
        tp = fp = fn = 0
        for row in rows:
            retrieved = row["retrieved"]
            refused = (
                not retrieved or retrieved[0]["score"] < cutoff or bool(row["refused"])
            )
            if row["expect"] == "refuse":
                tp, fn = tp + refused, fn + (not refused)
            else:
                fp += refused
        points.append(
            {
                "threshold": cutoff,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "refusal_recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                "refusal_precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                "false_refusal_rate": round(fp / len(answerable), 4),
                "f1": round(float(f1_of(tp, fp, fn)), 4),
            }
        )
    return points


def f1_of(tp: int, fp: int, fn: int) -> Fraction:
    """Exact F1 = 2tp / (2tp + fp + fn), so a tie is a tie and not a rounding."""
    return Fraction(2 * tp, 2 * tp + fp + fn) if tp else Fraction(0)


def select_threshold(points: list[dict]) -> tuple[float, bool]:
    """The cutoff with the best F1 that meets both constraints.

    Ties go to the lowest FP, then the lowest cutoff. When no cutoff meets
    both constraints, the same order applies to all of them and the second
    value is False.
    """
    meeting = [
        p
        for p in points
        if p["refusal_recall"] >= SWEEP_MIN_RECALL
        and p["false_refusal_rate"] <= SWEEP_MAX_FALSE_REFUSAL_RATE
    ]
    best = min(
        meeting or points,
        key=lambda p: (-f1_of(p["tp"], p["fp"], p["fn"]), p["fp"], p["threshold"]),
    )
    return best["threshold"], bool(meeting)


def field(args: argparse.Namespace, questions: list[dict]) -> dict:
    """Field mode: each question as its role, through `/api/query` and `/api/ask`.

    With `--sweep-threshold` the result is the threshold sweep instead of a
    report: the 25 dev questions that are not `deny`, asked with the cutoff
    at 0.0 so the model sees every retrieved question once.
    """
    sweep = args.sweep_threshold
    if sweep and args.split != "dev":
        raise RunAbortError("--sweep-threshold runs on the dev split only")
    if sweep:
        questions = [q for q in questions if q["expect"] != "deny"]
    started = time.perf_counter()
    low_power = low_power_mode()
    existing_tests = None if sweep else count_existing_tests()
    manifest = json.loads(
        (REPO_ROOT / "field" / "corpus" / "manifest.json").read_text("utf-8")
    )
    known = sorted({PurePosixPath(e["rel_path"]).name for e in manifest["files"]})

    from field.oidc_test_harness import LocalOidcHarness

    harness = LocalOidcHarness()
    with open_field_client(harness, args) as client:
        settings = client.app.state.settings
        if sweep:
            settings.refusal_score_threshold = 0.0
        rows = field_rows(
            client, harness, questions, known, settings.refusal_score_threshold
        )
        config = field_config(settings)
    if sweep:
        points = sweep_points(rows)
        selected, constraints_met = select_threshold(points)
        return {
            "split": "dev",
            "question_count": len(rows),
            "selected_threshold": selected,
            "constraints_met": constraints_met,
            "points": points,
        }
    prices = None
    if args.backend == "anthropic":
        prices = (args.input_price_per_mtok, args.output_price_per_mtok)
    return build_report(
        f"field_{args.split}",
        args.split,
        rows,
        summarize(rows, prices),
        ANSWER_METRICS,
        config_hash=config_hash(config),
        corpus_sha256=manifest["corpus_sha256"],
        model_backend=args.backend,
        model=config["model"],
        refusal_score_threshold=config["refusal_score_threshold"],
        low_power_mode=low_power,
        existing_test_count=existing_tests,
        config=config,
        duration_s=round(time.perf_counter() - started),
        pricing=prices
        and {"input_usd_per_mtok": prices[0], "output_usd_per_mtok": prices[1]},
    )


# A mode takes (args, questions) and returns the report.
MODES: dict[str, Callable[[argparse.Namespace, list[dict]], dict]] = {
    "run0": run0,
    "retrieval-only": retrieval_only,
    "field": field,
}


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=sorted(MODES), required=True)
    parser.add_argument("--split", choices=("dev", "heldout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="run0: ingest and retrieve twice and compare the rank fingerprints",
    )
    parser.add_argument(
        "--allow-heldout-once",
        action="store_true",
        help="needed for --split heldout; the held-out split runs one time (T11)",
    )
    parser.add_argument(
        "--sweep-threshold",
        action="store_true",
        help="field, dev only: sweep 19 refusal cutoffs and write threshold_sweep.json",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "anthropic"),
        default="ollama",
        help="field: the model backend; anthropic is a paid API call",
    )
    parser.add_argument(
        "--input-price-per-mtok",
        type=float,
        help="anthropic: USD per million input tokens, from the live pricing page",
    )
    parser.add_argument(
        "--output-price-per-mtok",
        type=float,
        help="anthropic: USD per million output tokens, from the live pricing page",
    )
    parser.add_argument("--chroma-host", default="localhost")
    parser.add_argument("--chroma-port", type=int, default=8000)
    parser.add_argument("--chroma-persist-dir", type=Path)
    parser.add_argument("--collection", default="docmind")
    args = parser.parse_args(argv)

    if args.split == "heldout" and not args.allow_heldout_once:
        sys.stderr.write(
            "ABORT: the held-out split runs once, after the config freeze."
            " Pass --allow-heldout-once to run it.\n"
        )
        return 2
    if args.sweep_threshold and args.mode != "field":
        sys.stderr.write("ABORT: --sweep-threshold needs --mode field.\n")
        return 2
    if args.backend == "anthropic":
        if args.mode != "field":
            sys.stderr.write("ABORT: --backend anthropic needs --mode field.\n")
            return 2
        if args.input_price_per_mtok is None or args.output_price_per_mtok is None:
            sys.stderr.write(
                "ABORT: --backend anthropic needs --input-price-per-mtok and"
                " --output-price-per-mtok (USD per million tokens). Read both"
                " on the live Anthropic pricing page. No model was called.\n"
            )
            return 2
    args.output = args.output.resolve()  # run0 changes the working directory
    setup_logging()  # logs go to stderr; stdout keeps the pass line
    try:
        report = MODES[args.mode](args, load_questions(args.split))
    except RunAbortError as exc:
        sys.stderr.write(f"ABORT: {exc}\n")
        return 2
    write_report(report, args.output)
    if args.sweep_threshold:
        sys.stdout.write(
            f"SWEEP_OK selected_threshold={report['selected_threshold']}"
            f" constraints_met={report['constraints_met']}\n"
        )
        return 0
    tag = {"run0": "RUN0_OK", "field": "FIELD_OK"}.get(args.mode, "RETRIEVAL_OK")
    sys.stdout.write(
        f"{tag} rank_fingerprint={report['rank_fingerprint']}"
        f" existing_tests={report['existing_test_count']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
