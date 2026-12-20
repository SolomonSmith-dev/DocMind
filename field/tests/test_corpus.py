"""T2: the simulated Harbor Ridge corpus has the agreed shape and is repeatable."""

import collections
import fnmatch
import hashlib
import json
import re
import socket
from pathlib import Path

import openpyxl
import pymupdf
import pytest
import yaml

from field.corpus.make_corpus import (
    DECLARED_FAKE_VALUES,
    DEFAULT_VENDORED_DIR,
    REPO_ROOT,
    VERSION_RE,
    build_corpus,
)

# format: (found, unique, duplicates, superseded, folders). Design Part 1 Section 4.
EXPECTED = {
    "pdf_text": (
        23,
        22,
        1,
        4,
        {"executive", "finance", "vendors", "leases", "policies"},
    ),
    "pdf_scan": (10, 10, 0, 0, {"vendors", "maintenance", "leases"}),
    "docx": (20, 18, 2, 2, {"leases", "policies", "executive", "maintenance"}),
    "xlsx": (6, 6, 0, 0, {"finance", "vendors", "maintenance"}),
    "eml": (14, 14, 0, 0, {"vendors", "leases", "maintenance", "finance"}),
    "txt": (7, 6, 1, 0, {"maintenance", "policies"}),
}
WRITTEN = ("manifest.json", "ground_truth_pages.json")
COMMITTED = REPO_ROOT / "field" / "corpus"


def _load(folder: Path, name: str) -> dict:
    return json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manifest(seed42_corpus_dir: Path) -> dict:
    return _load(seed42_corpus_dir.parent, "manifest.json")


@pytest.fixture(scope="module")
def truth(seed42_corpus_dir: Path) -> dict:
    return _load(seed42_corpus_dir.parent, "ground_truth_pages.json")


def test_corpus_counts_equal_80(seed42_corpus_dir, manifest, truth):
    files = manifest["files"]
    on_disk = [path for path in seed42_corpus_dir.rglob("*") if path.is_file()]
    assert manifest["file_count"] == len(files) == len(on_disk) == 80

    superseded = {f["supersedes"] for f in files if f["supersedes"]}
    assert {f["format"] for f in files} == EXPECTED.keys()
    for fmt, (found, unique, duplicates, old, folders) in EXPECTED.items():
        rows = [f for f in files if f["format"] == fmt]
        assert len(rows) == found, fmt
        assert sum(not f["is_duplicate"] for f in rows) == unique, fmt
        assert sum(f["is_duplicate"] for f in rows) == duplicates, fmt
        assert sum(f["rel_path"] in superseded for f in rows) == old, fmt
        assert {f["rel_path"].split("/")[0] for f in rows} == folders, fmt
        assert all(f["scanned"] == (fmt == "pdf_scan") for f in rows), fmt

    # The doctor probe (T13) asks for this price as a managers-only fact.
    assert "$48,600" in truth["documents"]["vendors/elevator_bid_2026.pdf"]["1"]

    # A scan is one image per page with no text layer. A text PDF has text.
    for f in files:
        if f["format"] in ("pdf_scan", "pdf_text"):
            pages = list(pymupdf.open(seed42_corpus_dir / f["rel_path"]))
            for page in pages:
                assert bool(page.get_text().strip()) != f["scanned"], f["rel_path"]
                assert not f["scanned"] or len(page.get_images()) == 1

    # At least one spreadsheet cell holds a numeric 0 (T6 must keep it).
    zeros = [
        cell
        for f in files
        if f["format"] == "xlsx"
        for sheet in openpyxl.load_workbook(seed42_corpus_dir / f["rel_path"])
        for row in sheet.iter_rows(values_only=True)
        for cell in row
        if cell == 0 and cell is not False
    ]
    assert zeros


def test_corpus_determinism_two_offline_runs(seed42_corpus_dir, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("the generator opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    runs = []
    for name in ("a", "b"):
        build_corpus(42, tmp_path / name / "files", DEFAULT_VENDORED_DIR)
        runs.append([(tmp_path / name / written).read_bytes() for written in WRITTEN])
    assert runs[0] == runs[1]
    first = [(seed42_corpus_dir.parent / written).read_bytes() for written in WRITTEN]
    assert runs[0] == first


def test_manifest_synthetic_flag_and_sha256(seed42_corpus_dir, manifest, truth):
    assert manifest["synthetic"] is True
    assert manifest["seed"] == 42

    files = manifest["files"]
    assert [f["rel_path"] for f in files] == sorted(f["rel_path"] for f in files)
    lines = ""
    for f in files:
        data = (seed42_corpus_dir / f["rel_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["content_sha256"], f["rel_path"]
        lines += f"{f['content_sha256']}  {f['rel_path']}\n"
    assert hashlib.sha256(lines.encode()).hexdigest() == manifest["corpus_sha256"]

    assert truth["corpus_sha256"] == manifest["corpus_sha256"]
    assert list(truth["documents"]) == [f["rel_path"] for f in files]
    for rel, pages in truth["documents"].items():
        assert pages and all(text.strip() for text in pages.values()), rel

    # The committed manifest and ground truth describe this same corpus. Hashes
    # and vendored PDF text are left out: they can differ between platforms.
    def shape(data: dict) -> list[dict]:
        return [{**f, "content_sha256": None} for f in data["files"]]

    assert shape(_load(COMMITTED, "manifest.json")) == shape(manifest)
    committed = _load(COMMITTED, "ground_truth_pages.json")["documents"]
    assert committed.keys() == truth["documents"].keys()
    for rel, pages in truth["documents"].items():
        if "/epa_" not in rel:
            assert committed[rel] == pages, rel


def test_six_superseded_pairs_match_version_pattern(manifest, truth):
    files = manifest["files"]
    pairs = [(f["rel_path"], f["supersedes"]) for f in files if f["supersedes"]]
    assert len(pairs) == 6
    formats = {f["rel_path"]: f["format"] for f in files}
    assert collections.Counter(formats[new] for new, _ in pairs) == {
        "pdf_text": 4,
        "docx": 2,
    }
    for new, old in pairs:
        new_folder, _, new_name = new.rpartition("/")
        old_folder, _, old_name = old.rpartition("/")
        new_match, old_match = VERSION_RE.match(new_name), VERSION_RE.match(old_name)
        assert new_match and old_match, (new, old)
        assert new_folder == old_folder
        assert new_match["family"] == old_match["family"]
        assert new_match["ext"] == old_match["ext"]
        assert (new_match["n"], old_match["n"]) == ("2", "1")
        assert new_match["date"] > old_match["date"]
        assert formats[old] == formats[new]
        assert truth["documents"][new] != truth["documents"][old]

    versioned = {rel for rel in formats if VERSION_RE.match(rel.rpartition("/")[2])}
    assert versioned == {rel for pair in pairs for rel in pair}


def test_four_exact_duplicates_exist(seed42_corpus_dir, manifest):
    by_path = {f["rel_path"]: f for f in manifest["files"]}
    copies = [f for f in by_path.values() if f["is_duplicate"]]
    assert len(copies) == 4
    assert collections.Counter(f["format"] for f in copies) == {
        "pdf_text": 1,
        "docx": 2,
        "txt": 1,
    }
    for copy in copies:
        original = by_path[copy["duplicate_of"]]
        assert not original["is_duplicate"]
        assert copy["content_sha256"] == original["content_sha256"]
        assert (seed42_corpus_dir / copy["rel_path"]).read_bytes() == (
            seed42_corpus_dir / original["rel_path"]
        ).read_bytes()
        if copy["format"] == "pdf_text":
            folders = {
                copy["rel_path"].split("/")[0],
                original["rel_path"].split("/")[0],
            }
            assert folders == {"finance", "leases"}

    assert all(f["duplicate_of"] is None for f in by_path.values() if f not in copies)
    assert len({f["content_sha256"] for f in by_path.values()}) == 76


def test_no_undeclared_pii_patterns(seed42_corpus_dir, manifest, truth):
    declared = {v for group in DECLARED_FAKE_VALUES.values() for v in group.values()}
    texts = [text for pages in truth["documents"].values() for text in pages.values()]
    texts += [f["rel_path"] for f in manifest["files"]]
    texts += [
        (seed42_corpus_dir / f["rel_path"]).read_text(encoding="ascii")
        for f in manifest["files"]
        if f["format"] in ("txt", "eml")
    ]
    corpus = "\n".join(texts)

    emails = set(re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", corpus))
    assert emails, "the corpus should hold some fake email addresses"
    assert emails <= declared
    assert all(email.endswith("@harborridge-sim.example") for email in emails)

    nine_digit = set(re.findall(r"(?<!\d)\d{9}(?!\d)", corpus))
    assert nine_digit, "the corpus should hold some fake 9-digit IDs"
    assert nine_digit <= set(DECLARED_FAKE_VALUES["ids"].values())

    # No ID written the way a U.S. Social Security number or EIN is written.
    assert not re.findall(r"(?<!\d)(?:\d{3}-\d{2}-\d{4}|\d{2}-\d{7})(?!\d)", corpus)


def test_every_file_matches_access_rules(seed42_corpus_dir, manifest):
    rules = yaml.safe_load((REPO_ROOT / "field" / "access-rules.yaml").read_text())
    assert rules["default_deny"] is True

    def allowed(rel_path: str) -> list[str]:
        matches = [
            rule
            for rule in rules["rules"]
            if fnmatch.fnmatchcase(rel_path, rule["pattern"])
        ]
        assert matches, f"{rel_path} matches no access rule"
        # Longest non-wildcard prefix wins; on a tie, the last rule.
        return max(reversed(matches), key=lambda r: len(r["pattern"].split("*")[0]))[
            "groups"
        ]

    for f in manifest["files"]:
        assert (seed42_corpus_dir / f["rel_path"]).is_file()
        assert f["allowed_groups"] == allowed(f["rel_path"]), f["rel_path"]
        assert set(f["allowed_groups"]) <= set(rules["valid_groups"])
        assert f["group"] in {"managers", "leasing", "maintenance", "all_staff"}
