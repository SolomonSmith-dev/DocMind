"""Retrieval page-hit eval for DocMind.

Builds one PDF per corpus text, ingests it with the product pipeline, and
checks whether retrieve_chunks returns the gold page. No language model.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import fitz

from docmind.core.ingest import extract_pages, ingest_pdf

PAGE_SPLIT = re.compile(r"\n*<<<PAGE>>>\n*")
COLLECTION = "docmind_page_citation_eval"
# Port 0 does not connect. get_client then uses in-process ChromaDB,
# so a local server is neither required nor written to.
CHROMA_HOST = "127.0.0.1"
CHROMA_PORT = 0
LINE_WIDTH = 80
MAX_PDF_LINES = 58
SNIPPET_CHARS = 180


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def corpus_dir() -> Path:
    return repo_root() / "evals" / "corpus"


def questions_path() -> Path:
    return repo_root() / "evals" / "questions.json"


def default_results_path() -> Path:
    return repo_root() / "evals" / "results" / "page_citation.json"


def normalize(text: str) -> str:
    return " ".join(text.split())


def load_source_pages(path: Path) -> list[str]:
    parts = PAGE_SPLIT.split(path.read_text(encoding="utf-8").strip())
    pages = [part.strip() for part in parts if part.strip()]
    if not pages:
        raise ValueError(f"{path.name} has no pages")
    if any("<<<PAGE>>>" in page for page in pages):
        raise ValueError(f"{path.name} has a page marker inside a page")
    return pages


def source_pages_by_doc(directory: Path) -> dict[str, list[str]]:
    paths = sorted(directory.glob("*.txt"))
    if not paths:
        raise ValueError(f"no corpus texts in {directory}")
    return {path.name: load_source_pages(path) for path in paths}


def load_questions(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if not isinstance(questions, list):
        raise ValueError("questions.json field 'questions' must be a list")
    return questions


def evidence_locations(
    pages_by_doc: dict[str, list[str]],
    evidence: str,
) -> list[tuple[str, int]]:
    needle = normalize(evidence)
    found: list[tuple[str, int]] = []
    for name, pages in pages_by_doc.items():
        for index, page in enumerate(pages, start=1):
            if needle in normalize(page):
                found.append((name, index))
    return found


def pdf_name(document: str) -> str:
    return Path(document).with_suffix(".pdf").name


def gold_errors(
    questions: list[dict],
    pages_by_doc: dict[str, list[str]],
) -> list[str]:
    """Return label errors. An empty list means every gold page is unique."""
    errors: list[str] = []
    expected_ids = [f"q{number:02d}" for number in range(1, 21)]
    ids = [question.get("id") for question in questions]
    if ids != expected_ids:
        errors.append(f"question ids are {ids}, expected {expected_ids}")

    seen: set[str] = set()
    for question in questions:
        qid = question.get("id", "?")
        evidence = question.get("evidence", "")
        key = normalize(str(evidence))
        if not key:
            errors.append(f"{qid} has empty evidence")
            continue
        if key in seen:
            errors.append(f"{qid} repeats an evidence string")
        seen.add(key)
        if not str(question.get("question", "")).strip():
            errors.append(f"{qid} has an empty question")
        found = evidence_locations(pages_by_doc, str(evidence))
        gold = (question.get("document"), question.get("gold_page"))
        if found != [gold]:
            errors.append(f"{qid} evidence is on {found}, gold label is {gold}")
    return errors


def _wrap_paragraph(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines = [words[0]]
    for word in words[1:]:
        trial = f"{lines[-1]} {word}"
        if len(trial) <= width:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def _pdf_lines(text: str) -> list[str]:
    lines: list[str] = []
    paragraphs = [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    for index, paragraph in enumerate(paragraphs):
        if index:
            lines.append("")
        lines.extend(_wrap_paragraph(paragraph, LINE_WIDTH))
    return lines


def write_pdf(pages: list[str], dest: Path) -> None:
    document = fitz.open()
    try:
        for number, body in enumerate(pages, start=1):
            lines = _pdf_lines(body)
            if len(lines) > MAX_PDF_LINES:
                raise RuntimeError(
                    f"{dest.name} page {number} has {len(lines)} lines "
                    f"(limit {MAX_PDF_LINES})"
                )
            pdf_page = document.new_page()
            y = 54.0
            for line in lines:
                if line:
                    pdf_page.insert_text((54, y), line, fontsize=10, fontname="helv")
                y += 12
        document.save(dest)
    finally:
        document.close()


def extracted_text_by_doc(
    pages_by_doc: dict[str, list[str]],
    directory: Path,
) -> dict[str, list[str]]:
    """Write eval PDFs and return DocMind's extracted page text."""
    extracted: dict[str, list[str]] = {}
    for name, source_pages in pages_by_doc.items():
        pdf_path = directory / pdf_name(name)
        write_pdf(source_pages, pdf_path)
        pairs = extract_pages(pdf_path)
        numbers = [number for number, _text in pairs]
        expected = list(range(1, len(source_pages) + 1))
        if numbers != expected:
            raise RuntimeError(f"{name} extracted pages {numbers}, expected {expected}")
        texts = [text for _number, text in pairs]
        for index, source in enumerate(source_pages, start=1):
            if normalize(source) not in normalize(texts[index - 1]):
                raise RuntimeError(
                    f"{name} page {index} lost text when the PDF was read back"
                )
        extracted[pdf_name(name)] = texts
    return extracted


def check_extracted_evidence(
    questions: list[dict],
    extracted_by_pdf: dict[str, list[str]],
) -> list[str]:
    """Gold evidence must sit on that PDF page and on no other page."""
    pages_by_doc = {
        name: pages
        for name, pages in (
            (Path(pdf).with_suffix(".txt").name, texts)
            for pdf, texts in extracted_by_pdf.items()
        )
    }
    errors: list[str] = []
    for question in questions:
        qid = question["id"]
        found = evidence_locations(pages_by_doc, question["evidence"])
        gold = (question["document"], question["gold_page"])
        if found != [gold]:
            errors.append(f"{qid} PDF text has evidence on {found}, gold is {gold}")
    return errors


def hit_at_k(
    retrieved: list[tuple[str, int]],
    document: str,
    gold_page: int,
    k: int,
) -> bool:
    """True when a top-k chunk cites the gold file and the gold page."""
    target = pdf_name(document)
    return any(
        filename == target and page == gold_page for filename, page in retrieved[:k]
    )


def rank_fingerprint(report: dict) -> str:
    """Hash of every stored rank. A page change changes the hash."""
    lines = []
    for row in report["questions"]:
        parts = [row["id"]]
        for item in row["retrieved"]:
            score = json.dumps(item["score"])
            parts.append(
                f"{item['rank']}:{item['source_filename']}:"
                f"{item['page_number']}:{score}"
            )
        lines.append(" ".join(parts))
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return digest[:16]


def published_lines(report: dict) -> list[str]:
    n = report["n_questions"]
    hit5 = report["hit_at_5"]["hits"]
    hit1 = report["hit_at_1"]["hits"]
    return [
        f"Page hit@5 is {hit5} of {n}.",
        f"Page hit@1 is {hit1} of {n}.",
        f"Rank fingerprint is {report['rank_fingerprint']}.",
    ]


def _fraction(hits: int, n: int) -> dict[str, int | str]:
    return {"hits": hits, "n": n, "rate": f"{hits / n:.3f}"}


@contextmanager
def measurement_sandbox() -> Iterator[Path]:
    """Run with no repo .env, no Chroma env vars, and no Hub token.

    Chroma's Settings reads `./.env` from the process working directory.
    Hugging Face sends a cached token unless implicit tokens are disabled
    before `huggingface_hub` is imported.
    """
    previous_cwd = Path.cwd()
    previous_env: dict[str, str | None] = {}
    for key in list(os.environ):
        if key.upper().startswith("CHROMA"):
            previous_env[key] = os.environ.pop(key)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if key not in previous_env and key in os.environ:
            previous_env[key] = os.environ.pop(key)
    proxy_names = {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SOCKS_PROXY",
        "SOCKS5_PROXY",
        "WS_PROXY",
        "WSS_PROXY",
    }
    for key in list(os.environ):
        if key in previous_env:
            continue
        if key.upper() in proxy_names or key.upper().endswith("_PROXY"):
            previous_env[key] = os.environ.pop(key)
    for key in (
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_OFFLINE",
    ):
        if key not in previous_env:
            previous_env[key] = os.environ.get(key)
        os.environ[key] = "1"

    with tempfile.TemporaryDirectory(prefix="docmind-page-citation-") as tmp_name:
        sandbox = Path(tmp_name)
        os.chdir(sandbox)
        try:
            if (sandbox / ".env").exists():
                raise RuntimeError("score sandbox contains a .env file")
            yield sandbox
        finally:
            try:
                os.chdir(previous_cwd)
            finally:
                for key, value in previous_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


def _assert_hub_token_blocked() -> None:
    """Fail before embedding import if a token or a .env file is still visible."""
    if (Path.cwd() / ".env").exists():
        raise RuntimeError("score process working directory contains a .env file")
    leaked = [
        key
        for key in os.environ
        if key.upper().startswith("CHROMA")
        or key in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    ]
    if leaked:
        raise RuntimeError("score process still has Chroma or Hub token env vars")
    for key in (
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_OFFLINE",
    ):
        if os.environ.get(key) != "1":
            raise RuntimeError(f"{key} is not set for the score process")

    import huggingface_hub.constants as hub_constants
    from huggingface_hub.utils import get_token_to_send

    if hub_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN is not True:
        raise RuntimeError("Hugging Face implicit token is still enabled")
    if get_token_to_send(None) is not None:
        raise RuntimeError("Hugging Face would send a token")


def _refuse_network_chroma() -> None:
    """Make Chroma's HTTP constructors raise before they open a connection.

    retrieve_chunks calls get_client, and get_client tries HttpClient first.
    A proxy can turn that attempt into HTTP requests before the fallback.
    """
    import chromadb

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise ConnectionError("page-citation eval refuses a Chroma HTTP client")

    chromadb.HttpClient = refuse
    chromadb.AsyncHttpClient = refuse


def _require_local_chroma() -> str:
    """Return the in-process API name. Refuse a networked client.

    HttpClient and EphemeralClient both return chromadb.api.client.Client.
    The API implementation on the client settings is what selects the server.
    """
    from chromadb.api.base_http_client import BaseHTTPClient

    from docmind.core.retrieval import get_client

    client = get_client(host=CHROMA_HOST, port=CHROMA_PORT)
    try:
        settings = client._system.settings
        server = client._server
    except AttributeError as exc:
        raise RuntimeError("could not read the Chroma client settings") from exc
    impl = settings.chroma_api_impl or ""
    local_impls = {
        "chromadb.api.rust.RustBindingsAPI",
        "chromadb.api.segment.SegmentAPI",
    }
    http_server = isinstance(server, BaseHTTPClient)
    if (
        impl not in local_impls
        or settings.is_persistent
        or bool(settings.chroma_server_host)
        or http_server
    ):
        raise RuntimeError(
            "refusing a networked Chroma client: "
            f"impl={impl} persistent={bool(settings.is_persistent)} "
            f"has_host={bool(settings.chroma_server_host)} "
            f"http_server={http_server}"
        )
    return impl


def run_measurement(top_k: int = 5) -> dict:
    """Ingest the corpus and score retrieval. Raises if a gold label is wrong."""
    questions = load_questions(questions_path())
    pages_by_doc = source_pages_by_doc(corpus_dir())
    source_errors = gold_errors(questions, pages_by_doc)
    if source_errors:
        raise RuntimeError("gold labels failed:\n" + "\n".join(source_errors))

    # Sandbox before the embedding and Chroma imports so those libraries
    # do not read a .env file or a Hub token.
    with measurement_sandbox() as tmp:
        _assert_hub_token_blocked()
        _refuse_network_chroma()
        from docmind.core.embedding import generate_embeddings
        from docmind.core.retrieval import reset_client, retrieve_chunks, store_chunks

        model_name = (
            inspect.signature(generate_embeddings).parameters["model_name"].default
        )
        retrieve_default = (
            inspect.signature(retrieve_chunks).parameters["top_k"].default
        )
        if retrieve_default != 5:
            raise RuntimeError(
                f"retrieve_chunks top_k default is {retrieve_default}, not 5"
            )
        if top_k != retrieve_default:
            raise RuntimeError(
                f"this eval reports top_k {retrieve_default}, not {top_k}"
            )

        chunk_size = inspect.signature(ingest_pdf).parameters["chunk_size"].default
        chunk_overlap = (
            inspect.signature(ingest_pdf).parameters["chunk_overlap"].default
        )

        reset_client()
        try:
            extracted = extracted_text_by_doc(pages_by_doc, tmp)
            pdf_errors = check_extracted_evidence(questions, extracted)
            if pdf_errors:
                raise RuntimeError("PDF check failed:\n" + "\n".join(pdf_errors))

            chroma_client = _require_local_chroma()
            total_chunks = 0
            total_pages = 0
            for name in pages_by_doc:
                pdf_path = tmp / pdf_name(name)
                ingested = ingest_pdf(
                    pdf_path,
                    doc_id=Path(name).stem,
                    filename=pdf_path.name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                total_pages += ingested.total_pages
                total_chunks += store_chunks(
                    ingested.chunks,
                    collection_name=COLLECTION,
                    host=CHROMA_HOST,
                    port=CHROMA_PORT,
                )

            rows = []
            for question in questions:
                results = retrieve_chunks(
                    question["question"],
                    collection_name=COLLECTION,
                    top_k=top_k,
                    host=CHROMA_HOST,
                    port=CHROMA_PORT,
                )
                retrieved = [
                    (item.source_filename, item.page_number) for item in results
                ]
                rows.append(
                    {
                        "id": question["id"],
                        "document": question["document"],
                        "gold_page": question["gold_page"],
                        "question": question["question"],
                        "evidence": question["evidence"],
                        "hit_at_1": hit_at_k(
                            retrieved, question["document"], question["gold_page"], 1
                        ),
                        "hit_at_5": hit_at_k(
                            retrieved, question["document"], question["gold_page"], 5
                        ),
                        "retrieved": [
                            {
                                "rank": rank,
                                "source_filename": item.source_filename,
                                "page_number": item.page_number,
                                "score": item.score,
                                "snippet": item.text[:SNIPPET_CHARS],
                            }
                            for rank, item in enumerate(results, start=1)
                        ],
                    }
                )
        finally:
            reset_client()

    rows = json.loads(json.dumps(rows))
    n = len(rows)
    hit1 = sum(1 for row in rows if row["hit_at_1"])
    hit5 = sum(1 for row in rows if row["hit_at_5"])
    return {
        "metric": "retrieval_page_hit_rate",
        "what_was_measured": (
            "Each question is scored only on retrieval. ingest_pdf chunked the "
            "eval PDF, store_chunks embedded those chunks, and retrieve_chunks "
            "returned the top 5. A hit means one of those chunks has the gold "
            "file name and the gold page number. No language model wrote an "
            "answer. Re-ranking was not called."
        ),
        "llm_called": False,
        "ollama_called": False,
        "rerank_called": False,
        "reads_dotenv": False,
        "sends_hub_token": False,
        "embedding_model": model_name,
        "chroma_client": chroma_client,
        "top_k": top_k,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chroma": "ephemeral",
        "n_questions": n,
        "n_pages": total_pages,
        "n_chunks": total_chunks,
        "n_documents": len(pages_by_doc),
        "hit_at_1": _fraction(hit1, n),
        "hit_at_5": _fraction(hit5, n),
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "sentence_transformers": version("sentence-transformers"),
        "chromadb": version("chromadb"),
        "rank_fingerprint": rank_fingerprint({"questions": rows}),
        "not_measured": [
            "generated answer text",
            "citation strings chosen by a language model",
            "Ollama",
            "cross-encoder re-ranking",
        ],
        "questions": rows,
    }


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DocMind page-citation retrieval eval")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check gold pages against the text. Do not embed or score.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_results_path(),
        help="Where to write the results JSON.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    questions = load_questions(questions_path())
    pages_by_doc = source_pages_by_doc(corpus_dir())
    errors = gold_errors(questions, pages_by_doc)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 2

    if args.check_only:
        with tempfile.TemporaryDirectory(prefix="docmind-page-citation-") as tmp_name:
            extracted = extracted_text_by_doc(pages_by_doc, Path(tmp_name))
            errors = check_extracted_evidence(questions, extracted)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 2
        print(f"gold pages checked: {len(questions)} questions")
        return 0

    try:
        report = run_measurement(top_k=args.top_k)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    write_report(report, args.output)
    for line in published_lines(report):
        print(line)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
