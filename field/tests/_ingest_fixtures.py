"""Ingest fixtures for field tests. T8 registers them in conftest.py; until
then, import them explicitly in the test module."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest
import yaml

from docmind.core import retrieval
from field.acl import load_access_rules
from field.ingest import run_ingest

RULES_PATH = Path(__file__).resolve().parents[1] / "access-rules.yaml"
FIELD_COLLECTION = "field_seed42"


def ocr_available() -> bool:
    return bool(shutil.which("ocrmypdf") and shutil.which("tesseract"))


@pytest.fixture(scope="session")
def access_rules_fixture(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """The real rules as `path` and `rules`, and `disjoint_path`: the same
    file with ``leases/**`` for leasing only, so a file copied between
    ``finance/`` and ``leases/`` has no group in common."""
    data = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    for rule in data["rules"]:
        if rule["pattern"] == "leases/**":
            rule["groups"] = ["leasing"]
    disjoint_path = tmp_path_factory.mktemp("rules") / "disjoint-rules.yaml"
    disjoint_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return SimpleNamespace(
        path=RULES_PATH,
        rules=load_access_rules(RULES_PATH),
        disjoint_path=disjoint_path,
    )


@pytest.fixture(scope="session")
def _field_chroma_client() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient()


@pytest.fixture(scope="session")
def field_ingest_report(
    seed42_corpus_dir: Path, _field_chroma_client: chromadb.ClientAPI
) -> dict:
    """The report of one ingest of the seed-42 corpus into in-process Chroma.

    With no OCR tools (CI), the scan text comes from ground_truth_pages.json.
    """
    data_dir = seed42_corpus_dir.parent
    retrieval.set_client(_field_chroma_client)
    try:
        return run_ingest(
            seed42_corpus_dir,
            RULES_PATH,
            data_dir / "manifest.json",
            collection=FIELD_COLLECTION,
            ocr=ocr_available(),
            reset_collection=True,
            skip_unsupported=True,  # T6 turns this off
            scan_text_fallback_path=data_dir / "ground_truth_pages.json",
        )
    finally:
        retrieval.reset_client()


@pytest.fixture
def field_chroma_collection(
    field_ingest_report: dict, _field_chroma_client: chromadb.ClientAPI
) -> Iterator[chromadb.Collection]:
    """The ingested seed-42 collection. Its client is injected for the test."""
    retrieval.set_client(_field_chroma_client)
    yield _field_chroma_client.get_collection(FIELD_COLLECTION)
    retrieval.reset_client()
