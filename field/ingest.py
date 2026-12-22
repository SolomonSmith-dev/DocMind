"""Batch ingest of a folder into the field collection.

Each file gets its access groups from the folder rules. Files with equal
content are stored once. Older versions are flagged. Image-only PDFs go
through OCR. The report lists every file that was skipped or failed.
"""

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import structlog
from chromadb.errors import NotFoundError

from docmind.config import Settings
from docmind.core.ingest import (
    IngestedDocument,
    _ingest_pages,
    ingest_document,
    ingest_pdf,
)
from docmind.core.retrieval import (
    ChromaUnavailableError,
    get_client,
    set_collection_metadata,
    store_chunks,
)
from docmind.logging import setup_logging
from field.acl import (
    acl_metadata_dict,
    intersect_duplicate_groups,
    load_access_rules,
    resolve_groups,
)
from field.versioning import compute_supersession

logger = structlog.get_logger()

_PDF = "application/pdf"
# extension -> (report format, MIME type for docmind.core.ingest)
_SUPPORTED = {
    ".pdf": ("pdf_text", _PDF),
    ".docx": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ".txt": ("txt", "text/plain"),
    ".xlsx": (
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    ".eml": ("eml", "message/rfc822"),
}
# extension -> report format, for formats whose parser is planned and not
# built. --skip-unsupported lists these as skipped. None is waiting now.
_NOT_YET: dict[str, str] = {}
_OCR_TIMEOUT_S = 300
STAND_IN = "stand-in scan text, not OCR"


def _ocr_pdf(path: Path, doc_id: str, filename: str) -> IngestedDocument:
    """Add a text layer with ocrmypdf (offline), then parse as a normal PDF."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ocr.pdf"
        subprocess.run(
            ["ocrmypdf", "--skip-text", "--deskew", str(path), str(out)],
            check=True,
            capture_output=True,
            timeout=_OCR_TIMEOUT_S,
        )
        return ingest_pdf(out, doc_id, filename)


def run_ingest(
    corpus_dir: Path,
    rules_path: Path,
    manifest_path: Path,
    collection: str = "docmind",
    chroma_host: str = "localhost",
    chroma_port: int = 8000,
    chroma_persist_dir: str = "",
    ocr: bool = True,
    reset_collection: bool = False,
    skip_unsupported: bool = False,
    dry_run: bool = False,
    scan_text_fallback_path: Path | None = None,
) -> dict:
    """Ingest every file under `corpus_dir` and return the report.

    `scan_text_fallback_path` is a ``ground_truth_pages.json``. With
    ``ocr=False`` its text stands in for OCR on image-only PDFs, for machines
    with no tesseract. The report then says so in ``scan_text_source``.
    """
    rules = load_access_rules(rules_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    fallback: dict[str, dict[str, str]] = {}
    if scan_text_fallback_path and not ocr:
        fallback = json.loads(scan_text_fallback_path.read_text(encoding="utf-8"))[
            "documents"
        ]

    counters = ("found", "parsed", "ocr", "deduped", "superseded", "failed")
    by_format: dict[str, dict[str, int]] = defaultdict(
        lambda: dict.fromkeys(counters, 0)
    )
    failures: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    conflicts: list[dict[str, object]] = []
    stand_in = chunks_written = 0

    def fail(rel_path: str, fmt: str, reason_code: str, detail: str) -> None:
        failures.append(
            {
                "rel_path": rel_path,
                "format": fmt,
                "reason_code": reason_code,
                "detail": detail,
            }
        )
        by_format[fmt]["failed"] += 1
        logger.warning(
            "field_ingest_file_failed", rel_path=rel_path, reason_code=reason_code
        )

    rel_paths = sorted(
        path.relative_to(corpus_dir).as_posix()
        for path in corpus_dir.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )
    by_hash: dict[str, list[str]] = defaultdict(list)
    for rel_path in rel_paths:
        ext = PurePosixPath(rel_path).suffix.lower()
        if ext in _SUPPORTED:
            content = (corpus_dir / rel_path).read_bytes()
            by_hash[hashlib.sha256(content).hexdigest()].append(rel_path)
            continue
        fmt = _NOT_YET.get(ext, ext.lstrip(".") or "unknown")
        by_format[fmt]["found"] += 1
        if skip_unsupported and ext in _NOT_YET:
            skipped.append({"rel_path": rel_path, "format": fmt})
        else:
            fail(rel_path, fmt, "UNSUPPORTED_FORMAT", f"no parser for {ext!r} files")
    supersession = compute_supersession(
        [rel_path for paths in by_hash.values() for rel_path in paths]
    )

    if reset_collection and not dry_run:
        client = get_client(
            chroma_host, chroma_port, field_mode=True, persist_dir=chroma_persist_dir
        )
        with contextlib.suppress(NotFoundError):
            client.delete_collection(collection)

    # rel_paths are sorted, so the first path of a hash is the copy that is kept.
    for sha, paths in by_hash.items():
        matched = [(p, groups) for p in paths if (groups := resolve_groups(p, rules))]
        matched_paths = [p for p, _ in matched]
        kept = matched_paths[0] if matched else paths[0]
        name = PurePosixPath(kept).name
        fmt, mime = _SUPPORTED[PurePosixPath(kept).suffix.lower()]
        doc_id = sha[:16]

        code = detail = ""
        doc = None
        try:
            doc = ingest_document(corpus_dir / kept, doc_id, name, mime)
        except Exception as exc:  # any parser error is one failed file, not a crash
            code, detail = "PARSE_ERROR", f"{type(exc).__name__}: {exc}"
        # shortcut: a PDF with some text pages and some image pages keeps only
        # its text pages; OCR every PDF when a customer has such files.
        if doc and mime == _PDF and not doc.chunks:
            fmt = "pdf_scan"
        by_format[fmt]["found"] += len(paths)

        for rel_path in paths:
            if rel_path not in matched_paths:
                fail(rel_path, fmt, "UNMATCHED_ACL", "no access rule matches this path")
        if not matched:
            continue
        groups, conflict = intersect_duplicate_groups(matched)
        if conflict:
            conflicts.append(
                {
                    "content_sha256": sha,
                    "paths": matched_paths,
                    "resolved_groups": list(groups),
                }
            )

        # A dry run counts the PDFs that need OCR. It does not run OCR.
        would_ocr = fmt == "pdf_scan" and ocr and dry_run
        if code:
            pass
        elif not groups:
            code = "ACL_EMPTY_INTERSECTION"
            detail = "copies of this file sit in folders that share no group"
        elif fmt == "pdf_scan" and ocr and not dry_run:
            try:
                doc = _ocr_pdf(corpus_dir / kept, doc_id, name)
            except (OSError, subprocess.SubprocessError) as exc:
                code, detail = "OCR_FAILED", str(exc)
        elif fmt == "pdf_scan" and kept in fallback:
            pages = [(int(number), text) for number, text in fallback[kept].items()]
            doc = _ingest_pages(pages, doc_id, name, "pdf_scan")
        if not code and not doc.chunks and not would_ocr:
            code, detail = "NO_TEXT_EXTRACTED", "no text came out of this file"
        if code:
            for rel_path in matched_paths:
                fail(rel_path, fmt, code, detail)
            continue

        info = supersession[kept]
        counts = by_format[fmt]
        counts["parsed"] += 1
        counts["deduped"] += len(matched) - 1
        counts["superseded"] += info.is_superseded
        if fmt == "pdf_scan":
            counts["ocr"] += ocr
            stand_in += not ocr
        if dry_run:
            continue
        extra = {
            "rel_path": kept,
            "format": fmt,
            **acl_metadata_dict(groups, rules.valid_groups),
            "is_superseded": info.is_superseded,
            "superseded_by": info.superseded_by,
            "doc_family": info.doc_family,
            "content_sha256": sha,
        }
        # shortcut: with no --reset-collection, chunks of an earlier run stay
        # (removed files, hashes that now fail); delete by doc_id when
        # incremental ingest is needed.
        chunks_written += store_chunks(
            doc.chunks,
            collection,
            chroma_host,
            chroma_port,
            extra_metadatas=[extra] * len(doc.chunks),
            field_mode=True,
            persist_dir=chroma_persist_dir,
        )

    manifest_files = {(f["rel_path"], f["content_sha256"]) for f in manifest["files"]}
    # Real files next to a synthetic manifest must not get the synthetic stamp.
    synthetic = manifest.get("synthetic") is True and all(
        (rel_path, sha) in manifest_files
        for sha, paths in by_hash.items()
        for rel_path in paths
    )
    formats = by_format.values()
    ocr_applied = sum(f["ocr"] for f in formats)
    report = {
        "run_id": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_dir": corpus_dir.as_posix(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "synthetic": synthetic,
        "dry_run": dry_run,
        "scan_text_source": (
            STAND_IN if stand_in else "ocrmypdf" if ocr_applied else "none"
        ),
        "totals": {
            "found": len(rel_paths),
            "parsed": sum(f["parsed"] for f in formats),
            "ocr_applied": ocr_applied,
            "scan_text_stand_in": stand_in,
            "deduped_skipped": sum(f["deduped"] for f in formats),
            "superseded_flagged": sum(f["superseded"] for f in formats),
            "acl_conflicts": len(conflicts),
            "failed": len(failures),
            "chunks_written": chunks_written,
        },
        "by_format": dict(sorted(by_format.items())),
        "acl_conflicts": conflicts,
        "skipped_unsupported": skipped,
        "failures": failures,
    }
    if not dry_run and not failures:
        set_collection_metadata(
            {
                "synthetic": synthetic,
                "manifest_sha256": report["manifest_sha256"],
                "ingested_at": report["run_id"],
            },
            collection,
            chroma_host,
            chroma_port,
            field_mode=True,
            persist_dir=chroma_persist_dir,
        )
    logger.info("field_ingest_done", dry_run=dry_run, **report["totals"])
    return report


def summary_line(report: dict) -> str:
    totals = report["totals"]
    line = (
        f"found={totals['found']} ocr_applied={totals['ocr_applied']}"
        f" deduped_skipped={totals['deduped_skipped']}"
        f" superseded_flagged={totals['superseded_flagged']}"
        f" failed={totals['failed']}"
        f" skipped_unsupported={len(report['skipped_unsupported'])}"
    )
    if totals["scan_text_stand_in"]:
        line += f" scan_text_stand_in={totals['scan_text_stand_in']} ({STAND_IN})"
    return line


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus-dir", type=Path, default=Path("field/corpus/files"))
    parser.add_argument("--rules", type=Path, default=Path("field/access-rules.yaml"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("field/corpus/manifest.json")
    )
    parser.add_argument("--report", type=Path, default=Path("field/ingest-report.json"))
    parser.add_argument("--collection", default=settings.chroma_collection)
    parser.add_argument("--chroma-host", default=settings.chroma_host)
    parser.add_argument("--chroma-port", type=int, default=settings.chroma_port)
    parser.add_argument("--chroma-persist-dir", default=settings.chroma_persist_dir)
    parser.add_argument(
        "--ocr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run ocrmypdf on image-only PDFs",
    )
    parser.add_argument("--reset-collection", action="store_true")
    parser.add_argument(
        "--skip-unsupported",
        action="store_true",
        help="list files of a planned format as skipped (no such format now)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="write nothing: no chunks, no report file",
    )
    args = parser.parse_args(argv)

    setup_logging()  # logs go to stderr; stdout keeps the summary line
    try:
        report = run_ingest(
            args.corpus_dir,
            args.rules,
            args.manifest,
            collection=args.collection,
            chroma_host=args.chroma_host,
            chroma_port=args.chroma_port,
            chroma_persist_dir=args.chroma_persist_dir,
            ocr=args.ocr,
            reset_collection=args.reset_collection,
            skip_unsupported=args.skip_unsupported,
            dry_run=args.dry_run,
        )
    except ChromaUnavailableError as exc:
        sys.stderr.write(f"ABORT: {exc}\n")
        return 2
    # The default report path is the record of the last real ingest.
    if not args.dry_run:
        write_report(report, args.report)
    sys.stdout.write(summary_line(report) + "\n")
    return 2 if report["totals"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
