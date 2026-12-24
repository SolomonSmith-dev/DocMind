from pathlib import Path

import pytest

from field.corpus.make_corpus import DEFAULT_VENDORED_DIR, build_corpus
from field.eval import run

# Importing a fixture here registers it for every module in field/tests.
from field.tests._ingest_fixtures import (  # noqa: F401
    _field_chroma_client,
    access_rules_fixture,
    field_chroma_collection,
    field_ingest_report,
)
from field.tests._oidc_fixtures import (  # noqa: F401
    field_test_client,
    mock_jwks_server,
    rsa_oidc_keypair,
)


@pytest.fixture(scope="session")
def seed42_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The seed-42 corpus in a temp folder.

    The 80 files are in the returned folder. ``manifest.json`` and
    ``ground_truth_pages.json`` are in its parent.
    """
    files_dir = tmp_path_factory.mktemp("harbor_ridge") / "files"
    build_corpus(42, files_dir, DEFAULT_VENDORED_DIR)
    return files_dir


# (role, bucket, format, expect) of the 5 made-up rows in each sample file.
_SAMPLE_ROWS = (
    ("leasing", "single_doc", "pdf_text", "answer"),
    ("maintenance", "multi_doc_table", "xlsx", "answer"),
    ("managers", "stale_trap", "docx", "answer"),
    ("leasing", "refuse", None, "refuse"),
    ("maintenance", "deny", "pdf_text", "deny"),
)


def _sample_report(
    run_name: str, split: str, first_id: int, wrong: int, field_mode: bool, **extra
) -> dict:
    """A made-up report of 5 rows. The first `wrong` rows have a wrong answer.

    The runner's own code scores the rows and builds the report, so the keys
    are the real ones.
    """
    rows = []
    for n, (role, bucket, fmt, expect) in enumerate(_SAMPLE_ROWS):
        answerable = expect == "answer"
        name = f"sample_{n}.{(fmt or 'txt').split('_')[0]}"
        question = {
            "id": f"q{first_id + n:02d}",
            "role": role,
            "bucket": bucket,
            "format": fmt,
            "expect": expect,
            "must_contain": ["42"] if answerable else [],
            "gold_sources": (
                [{"source_filename": name, "locator": "1"}] if answerable else []
            ),
        }
        retrieved = [
            {
                "rank": 1,
                "source_filename": name,
                "page_number": 1,
                "page_label": None,
                "score": round(0.5 + n / 100, 4),
            }
        ]
        response = {
            "answer": f"{41 if n < wrong else 42} [{name}, p.1]",
            "model": "sample-model",
            "sources": [],
            "citations": [],
            "chunks_used": 1,
            "input_tokens": 100 + n,
            "output_tokens": 10 + n,
        }
        if not answerable:
            response = {
                "answer": run.UNIFORM_REFUSAL,
                "model": "none",
                "sources": [],
                "citations": [],
                "chunks_used": 0,
            }
        row = run.score_row(
            question,
            retrieved,
            response,
            refused=not answerable,
            latency_ms=1000 * (wrong + 1) + 100 * n,
            known_filenames=[name],
        )
        if field_mode and not answerable:
            row["uniform_payload"] = True
        row["cause_class"] = run.cause_class(row, question, {})
        rows.append(row)
    config = {
        "model": "sample-model",
        "refusal_score_threshold": 0.5 if field_mode else None,
        "chunk_size": 1,
        "chunk_overlap": 0,
        "embedding_model": "sample-embedder",
        "top_k": run.TOP_K,
        "enable_rerank": False,
    }
    if field_mode:
        config["field_mode"] = True
    return run.build_report(
        run_name,
        split,
        rows,
        run.summarize(rows),
        run.ANSWER_METRICS,
        measured_at="2000-01-01T00:00:00Z",
        config_hash="0" * 16,
        corpus_sha256="0" * 64,
        model_backend="ollama",
        model="sample-model",
        refusal_score_threshold=config["refusal_score_threshold"],
        low_power_mode=False,
        existing_test_count=1,
        config=config,
        duration_s=1,
        **extra,
    )


@pytest.fixture
def sample_results_dir(tmp_path: Path) -> Path:
    """A folder of small made-up result files in the real schemas (T14a, T15).

    It holds `run0.json`, `final_dev.json`, `heldout.json` (5 rows each) and
    `threshold_sweep.json`. Every number is made up and is not a result: the
    model is `sample-model`, the hashes are zeros and the files are
    `sample_<n>`. The three reports have different counts, so a mix-up shows.
    """
    ingest = {
        "files_by_format": {"pdf_text": 2, "xlsx": 1},
        "failed_by_format": {"xlsx": 1},
        "failures": [
            {
                "rel_path": "sample/sample_1.xlsx",
                "format": "xlsx",
                "reason_code": "HTTP_415",
                "detail": "made up",
            }
        ],
        "format_drift": [],
    }
    reports = {
        "run0.json": _sample_report("run0", "dev", 1, 2, False, ingest=ingest),
        "final_dev.json": _sample_report("field_dev", "dev", 1, 0, True, pricing=None),
        "heldout.json": _sample_report(
            "field_heldout", "heldout", 31, 1, True, pricing=None
        ),
    }
    swept = [r for r in reports["final_dev.json"]["questions"] if r["expect"] != "deny"]
    points = run.sweep_points(swept)
    selected, constraints_met = run.select_threshold(points)
    reports["threshold_sweep.json"] = {
        "split": "dev",
        "question_count": len(swept),
        "selected_threshold": selected,
        "constraints_met": constraints_met,
        "points": points,
    }
    results_dir = tmp_path / "sample_results"
    for name, report in reports.items():
        run.write_report(report, results_dir / name)
    return results_dir
