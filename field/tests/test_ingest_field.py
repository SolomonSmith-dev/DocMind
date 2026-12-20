"""Field ingest: OCR, duplicates, access groups, versions, collection stamp.

No test calls a language model or the network.
"""

# The fixtures are imported (T8 registers them in conftest.py), so their use
# as test parameters reads as a redefinition to pyflakes.
# ruff: noqa: F811

import hashlib
import json
import shutil
from pathlib import Path

import fitz
import pytest
import yaml

from docmind.core import retrieval
from docmind.core.ingest import Chunk
from field import ingest
from field.acl import AccessRules, load_access_rules, resolve_groups
from field.tests._ingest_fixtures import (  # noqa: F401
    FIELD_COLLECTION,
    RULES_PATH,
    _field_chroma_client,
    access_rules_fixture,
    field_chroma_collection,
    field_ingest_report,
    ocr_available,
)
from field.versioning import (
    SupersessionInfo,
    VersionInfo,
    compute_supersession,
    parse_version_filename,
)

SCAN = "maintenance/boiler_inspection_sheet_kestrel_tower.pdf"
RENT_FINANCE = "finance/rent_increase_schedule_2026.pdf"
RENT_LEASES = "leases/rent_increase_schedule_2026.pdf"
SMOKING = "policies/smoking_policy.docx"
CHECKLIST = "maintenance/boiler_room_shutdown_checklist.txt"
DRY_RUN_LINE = (
    "found=80 ocr_applied=10 deduped_skipped=4 superseded_flagged=6"
    " failed=0 skipped_unsupported=20\n"
)


def _mini_corpus(tmp_path: Path, source: Path, files: dict[str, str]) -> Path:
    """A small corpus copied from `source`: {new rel_path: source rel_path}."""
    corpus = tmp_path / "files"
    for target, origin in files.items():
        (corpus / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / origin, corpus / target)
    return corpus


def _manifest(corpus_dir: Path) -> dict:
    path = corpus_dir.parent / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _record_store(monkeypatch) -> list[tuple[list[Chunk], dict]]:
    """Replace the Chroma writes of field.ingest: no embedding, no store."""
    stored: list[tuple[list[Chunk], dict]] = []

    def fake_store(chunks, *_args, **kwargs):
        stored.append((chunks, kwargs))
        return len(chunks)

    monkeypatch.setattr(ingest, "store_chunks", fake_store)
    monkeypatch.setattr(ingest, "set_collection_metadata", lambda *_a, **_k: None)
    return stored


def _metadatas(collection, where: dict | None = None) -> list[dict]:
    return collection.get(where=where, include=["metadatas"])["metadatas"]


@pytest.mark.ocr
@pytest.mark.skipif(
    not ocr_available(), reason="needs the ocrmypdf and tesseract binaries"
)
def test_ocr_runs_on_image_only_pdf(tmp_path, seed42_corpus_dir, monkeypatch):
    stored = _record_store(monkeypatch)
    corpus = _mini_corpus(tmp_path, seed42_corpus_dir, {SCAN: SCAN})
    data_dir = seed42_corpus_dir.parent

    report = ingest.run_ingest(corpus, RULES_PATH, data_dir / "manifest.json")

    assert report["failures"] == []
    assert report["totals"]["ocr_applied"] == 1
    assert report["scan_text_source"] == "ocrmypdf"
    truth = json.loads((data_dir / "ground_truth_pages.json").read_text("utf-8"))
    expected = set(" ".join(truth["documents"][SCAN].values()).casefold().split())
    text = " ".join(chunk.text for chunks, _ in stored for chunk in chunks)
    # OCR is not exact. At least half of the true words must come back.
    assert len(expected & set(text.casefold().split())) >= len(expected) / 2


def test_ocr_invokes_ocrmypdf_and_parses_result_mocked(
    tmp_path, seed42_corpus_dir, monkeypatch
):
    stored = _record_store(monkeypatch)
    corpus = _mini_corpus(tmp_path, seed42_corpus_dir, {SCAN: SCAN})
    manifest_path = seed42_corpus_dir.parent / "manifest.json"
    calls = []

    def fake_ocrmypdf(command, **kwargs):
        calls.append((command, kwargs))
        pdf = fitz.open()
        pdf.new_page().insert_text((72, 72), "Boiler pressure test passed")
        pdf.save(command[-1])
        pdf.close()

    monkeypatch.setattr(ingest.subprocess, "run", fake_ocrmypdf)
    report = ingest.run_ingest(corpus, RULES_PATH, manifest_path)

    [(command, kwargs)] = calls
    assert command[:4] == ["ocrmypdf", "--skip-text", "--deskew", str(corpus / SCAN)]
    assert kwargs["check"] is True
    assert report["failures"] == []
    assert report["totals"]["ocr_applied"] == 1
    assert report["totals"]["scan_text_stand_in"] == 0
    assert report["by_format"]["pdf_scan"]["ocr"] == 1
    assert report["scan_text_source"] == "ocrmypdf"
    [(chunks, store_kwargs)] = stored
    assert [chunk.text for chunk in chunks] == ["Boiler pressure test passed"]
    assert chunks[0].source_filename == Path(SCAN).name
    assert store_kwargs["field_mode"] is True
    assert store_kwargs["extra_metadatas"][0]["format"] == "pdf_scan"

    # ocrmypdf is not installed: the file fails loud, nothing is stored.
    def missing(command, **_kwargs):
        raise FileNotFoundError(2, "No such file or directory", command[0])

    stored.clear()
    monkeypatch.setattr(ingest.subprocess, "run", missing)
    report = ingest.run_ingest(corpus, RULES_PATH, manifest_path)
    [failure] = report["failures"]
    assert (failure["rel_path"], failure["reason_code"]) == (SCAN, "OCR_FAILED")
    assert failure["format"] == "pdf_scan" and stored == []

    # --no-ocr with no stand-in text is a failure too, never a silent skip.
    report = ingest.run_ingest(corpus, RULES_PATH, manifest_path, ocr=False)
    assert [f["reason_code"] for f in report["failures"]] == ["NO_TEXT_EXTRACTED"]
    assert stored == []


def test_dedupe_same_rules_skips_duplicate(
    tmp_path,
    seed42_corpus_dir,
    field_ingest_report,
    field_chroma_collection,
    capsys,
):
    report_path = tmp_path / "report.json"
    argv = [
        "--corpus-dir",
        str(seed42_corpus_dir),
        "--rules",
        str(RULES_PATH),
        "--manifest",
        str(seed42_corpus_dir.parent / "manifest.json"),
        "--report",
        str(report_path),
        "--skip-unsupported",
        "--dry-run",
    ]
    capsys.readouterr()  # drop what the fixtures printed
    assert ingest.main(argv) == 0
    assert capsys.readouterr().out == DRY_RUN_LINE
    assert not report_path.exists()

    totals = field_ingest_report["totals"]
    assert totals["found"] == 80 and totals["failed"] == 0
    assert totals["parsed"] == 56 and totals["deduped_skipped"] == 4
    assert totals["ocr_applied"] + totals["scan_text_stand_in"] == 10
    assert len(field_ingest_report["skipped_unsupported"]) == 20
    # (found, parsed, deduped, superseded): the corpus table of the design.
    assert {
        name: (c["found"], c["parsed"], c["deduped"], c["superseded"])
        for name, c in field_ingest_report["by_format"].items()
    } == {
        "pdf_text": (23, 22, 1, 4),
        "pdf_scan": (10, 10, 0, 0),
        "docx": (20, 18, 2, 2),
        "txt": (7, 6, 1, 0),
        "xlsx": (6, 0, 0, 0),
        "eml": (14, 0, 0, 0),
    }

    manifest = _manifest(seed42_corpus_dir)
    stored = _metadatas(field_chroma_collection)
    assert len(stored) == totals["chunks_written"]
    stored_paths = {meta["rel_path"] for meta in stored}
    copies = {f["rel_path"] for f in manifest["files"] if f["is_duplicate"]}
    originals = {f["duplicate_of"] for f in manifest["files"] if f["is_duplicate"]}
    assert len(copies) == 4 and SMOKING in originals
    assert not copies & stored_paths and originals <= stored_paths
    assert len(stored_paths) == 56

    # Two copies under the same rule: one stored document, no conflict entry.
    sha = next(
        f["content_sha256"] for f in manifest["files"] if f["rel_path"] == SMOKING
    )
    kept = _metadatas(field_chroma_collection, {"content_sha256": sha})
    assert {meta["rel_path"] for meta in kept} == {SMOKING}
    assert {meta["doc_id"] for meta in kept} == {sha[:16]}
    assert {meta["source_filename"] for meta in kept} == {"smoking_policy.docx"}
    assert sha not in {
        c["content_sha256"] for c in field_ingest_report["acl_conflicts"]
    }


def test_dedupe_conflicting_rules_keeps_intersection(
    seed42_corpus_dir, field_ingest_report, field_chroma_collection
):
    manifest = _manifest(seed42_corpus_dir)
    by_path = {f["rel_path"]: f for f in manifest["files"]}
    sha = by_path[RENT_FINANCE]["content_sha256"]
    assert by_path[RENT_LEASES]["content_sha256"] == sha

    # finance/ is managers only; leases/ is managers and leasing.
    assert field_ingest_report["acl_conflicts"] == [
        {
            "content_sha256": sha,
            "paths": [RENT_FINANCE, RENT_LEASES],
            "resolved_groups": ["managers"],
        }
    ]
    kept = _metadatas(field_chroma_collection, {"content_sha256": sha})
    assert kept and {meta["rel_path"] for meta in kept} == {RENT_FINANCE}
    for meta in kept:
        assert meta["acl_managers"] is True
        assert meta["acl_leasing"] is False and meta["acl_maintenance"] is False

    # Every stored chunk: the groups that the manifest allows on all copies.
    allowed: dict[str, set[str]] = {}
    for entry in manifest["files"]:
        groups = set(entry["allowed_groups"])
        allowed.setdefault(entry["content_sha256"], groups).intersection_update(groups)
    for meta in _metadatas(field_chroma_collection):
        stored = {g for g in ("managers", "leasing", "maintenance") if meta[f"acl_{g}"]}
        assert stored == allowed[meta["content_sha256"]], meta["rel_path"]


def test_dedupe_disjoint_rules_rejects_with_empty_intersection_code(
    tmp_path,
    seed42_corpus_dir,
    access_rules_fixture,
    field_chroma_collection,
    capsys,
):
    files = {RENT_FINANCE: RENT_FINANCE, RENT_LEASES: RENT_LEASES, SMOKING: SMOKING}
    corpus = _mini_corpus(tmp_path, seed42_corpus_dir, files)
    manifest_path = seed42_corpus_dir.parent / "manifest.json"
    sha = hashlib.sha256((corpus / RENT_FINANCE).read_bytes()).hexdigest()

    report = ingest.run_ingest(
        corpus,
        access_rules_fixture.disjoint_path,
        manifest_path,
        collection="field_disjoint",
        reset_collection=True,
    )

    assert [
        (f["rel_path"], f["format"], f["reason_code"]) for f in report["failures"]
    ] == [
        (RENT_FINANCE, "pdf_text", "ACL_EMPTY_INTERSECTION"),
        (RENT_LEASES, "pdf_text", "ACL_EMPTY_INTERSECTION"),
    ]
    assert report["acl_conflicts"] == [
        {
            "content_sha256": sha,
            "paths": [RENT_FINANCE, RENT_LEASES],
            "resolved_groups": [],
        }
    ]
    assert report["totals"]["failed"] == 2 and report["totals"]["parsed"] == 1

    # 0 chunks for that hash. The scan went on: the other file is stored.
    collection = retrieval.get_client().get_collection("field_disjoint")
    assert _metadatas(collection, {"content_sha256": sha}) == []
    assert {meta["rel_path"] for meta in _metadatas(collection)} == {SMOKING}
    assert collection.count() == report["totals"]["chunks_written"] > 0
    # A batch with a failure gets no stamp.
    assert "manifest_sha256" not in (collection.metadata or {})

    argv = [
        "--corpus-dir",
        str(corpus),
        "--rules",
        str(access_rules_fixture.disjoint_path),
        "--manifest",
        str(manifest_path),
        "--dry-run",
    ]
    capsys.readouterr()
    assert ingest.main(argv) == 2
    assert " failed=2 " in capsys.readouterr().out


def test_unmatched_path_fails_loud_with_unmatched_acl(
    tmp_path, seed42_corpus_dir, access_rules_fixture, capsys
):
    rules = access_rules_fixture.rules
    assert resolve_groups("unfiled/notes.txt", rules) == ()
    assert resolve_groups("notes.txt", rules) == ()
    assert resolve_groups(CHECKLIST, rules) == ("managers", "maintenance")

    # The longest non-wildcard prefix wins. On a tie, the last rule wins.
    nested = AccessRules(
        valid_groups=("managers", "leasing"),
        rules=(
            ("docs/hr/**", ("managers",)),
            ("docs/**", ("managers", "leasing")),
            ("docs/*.pdf", ("leasing",)),
        ),
    )
    assert resolve_groups("docs/hr/review.pdf", nested) == ("managers",)
    assert resolve_groups("docs/handbook.pdf", nested) == ("leasing",)
    assert resolve_groups("docs/handbook.txt", nested) == ("managers", "leasing")

    unsafe = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    unsafe["default_deny"] = False
    unsafe_path = tmp_path / "unsafe-rules.yaml"
    unsafe_path.write_text(yaml.safe_dump(unsafe), encoding="utf-8")
    with pytest.raises(ValueError, match="default_deny"):
        load_access_rules(unsafe_path)

    files = {"unfiled/notes.txt": CHECKLIST, SMOKING: SMOKING}
    corpus = _mini_corpus(tmp_path, seed42_corpus_dir, files)
    manifest_path = seed42_corpus_dir.parent / "manifest.json"
    report = ingest.run_ingest(corpus, RULES_PATH, manifest_path, dry_run=True)

    [failure] = report["failures"]
    assert failure["rel_path"] == "unfiled/notes.txt"
    assert failure["format"] == "txt" and failure["reason_code"] == "UNMATCHED_ACL"
    assert report["totals"]["failed"] == 1 and report["totals"]["parsed"] == 1
    # A file that is not in the manifest is not synthetic data.
    assert report["synthetic"] is False

    argv = ["--corpus-dir", str(corpus), "--rules", str(RULES_PATH)]
    argv += ["--manifest", str(manifest_path), "--dry-run"]
    capsys.readouterr()
    assert ingest.main(argv) == 2
    assert " failed=1 " in capsys.readouterr().out


def test_supersession_flags_older_version(
    seed42_corpus_dir, field_ingest_report, field_chroma_collection
):
    assert parse_version_filename("pet_policy_v2_2026-01-15.pdf") == VersionInfo(
        family="pet_policy", version=2, date="2026-01-15", ext="pdf"
    )
    assert parse_version_filename("Pet_Policy_V10_2026-01-15.PDF").version == 10
    assert parse_version_filename("rent_roll_2026.xlsx") is None
    assert parse_version_filename("pet_policy_v2.pdf") is None

    old = "policies/pet_policy_v1_2025-03-01.pdf"
    new = "policies/pet_policy_v2_2026-01-15.pdf"
    other = "leases/pet_policy_v1_2025-03-01.pdf"  # same name, another folder
    assert compute_supersession([new, old, other, SMOKING]) == {
        old: SupersessionInfo(True, "pet_policy_v2_2026-01-15.pdf", "pet_policy"),
        new: SupersessionInfo(False, "", "pet_policy"),
        other: SupersessionInfo(False, "", "pet_policy"),
        SMOKING: SupersessionInfo(False, "", ""),
    }
    # The date decides between two files with the same version number.
    later = "policies/pet_policy_v1_2025-06-01.pdf"
    assert compute_supersession([old, later])[old].superseded_by == Path(later).name

    # In the ingested corpus: the 6 pairs that the manifest names.
    pairs = {
        f["supersedes"]: f["rel_path"]
        for f in _manifest(seed42_corpus_dir)["files"]
        if f["supersedes"]
    }
    assert len(pairs) == 6 == field_ingest_report["totals"]["superseded_flagged"]
    flagged = {}
    for meta in _metadatas(field_chroma_collection):
        if meta["is_superseded"]:
            flagged[meta["rel_path"]] = meta["superseded_by"]
        else:
            assert meta["superseded_by"] == ""
            assert meta["rel_path"] not in pairs
    assert flagged == {v1: Path(v2).name for v1, v2 in pairs.items()}
    families = {
        meta["rel_path"]: meta["doc_family"]
        for meta in _metadatas(field_chroma_collection)
    }
    assert all(families[v1] == families[v2] != "" for v1, v2 in pairs.items())
    assert families[SMOKING] == ""


def test_collection_metadata_stores_synthetic_and_manifest_sha256(
    tmp_path, seed42_corpus_dir, field_ingest_report, field_chroma_collection, capsys
):
    manifest_path = seed42_corpus_dir.parent / "manifest.json"
    stamp = {
        "synthetic": True,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "ingested_at": field_ingest_report["run_id"],
    }
    assert field_ingest_report["synthetic"] is True
    assert field_ingest_report["manifest_sha256"] == stamp["manifest_sha256"]
    assert field_chroma_collection.metadata == stamp

    # hnsw:* keys are dropped (Chroma refuses them); the distance stays cosine.
    retrieval.set_collection_metadata(
        {**stamp, "hnsw:space": "l2"}, FIELD_COLLECTION, field_mode=True
    )
    again = retrieval.get_collection(FIELD_COLLECTION, field_mode=True)
    assert again.metadata == stamp
    assert again.configuration_json["hnsw"]["space"] == "cosine"

    # Field mode replaces a chunk that has the same id. Extra metadata cannot
    # replace the identity keys.
    for text in ("first text", "second text"):
        retrieval.store_chunks(
            [Chunk(text, "doc1", 1, 0, "a.txt")],
            "field_upsert",
            extra_metadatas=[{"rel_path": "x/a.txt", "doc_id": "other"}],
            field_mode=True,
        )
    rows = retrieval.get_collection("field_upsert").get()
    assert rows["documents"] == ["second text"]
    assert rows["metadatas"][0]["doc_id"] == "doc1"
    assert rows["metadatas"][0]["rel_path"] == "x/a.txt"

    # Field mode never falls back to in-memory Chroma: the ingest aborts.
    retrieval.reset_client()
    with pytest.raises(retrieval.ChromaUnavailableError):
        retrieval.get_client("localhost", 0, field_mode=True)
    report_path = tmp_path / "report.json"
    argv = ["--corpus-dir", str(seed42_corpus_dir), "--rules", str(RULES_PATH)]
    argv += ["--manifest", str(manifest_path), "--report", str(report_path)]
    argv += ["--chroma-host", "localhost", "--chroma-port", "0"]
    argv += ["--chroma-persist-dir", "", "--reset-collection", "--skip-unsupported"]
    assert ingest.main(argv) == 2
    assert capsys.readouterr().err.rstrip().splitlines()[-1].startswith("ABORT: ")
    assert not report_path.exists()
