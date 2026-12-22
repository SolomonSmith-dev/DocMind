"""T14a: the managers-only ingest report endpoint and the static eval report.

No test calls a language model, a browser or the network.
"""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docmind.app import create_app
from docmind.core.auth import create_access_token
from field.eval import render_report

FIELD_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = FIELD_DIR / "eval"
REPORT_HTML = EVAL_DIR / "report.html"
URL = "/api/field/ingest-report"
TITLE = 'title="Layout adapted from Gee\'s Bend quilt block geometry"'

# A made-up ingest report in the real schema. No number here is a result.
SAMPLE_INGEST = {
    "run_id": "made-up-run",
    "scan_text_source": "none",
    "totals": {
        "found": 912,
        "parsed": 801,
        "ocr_applied": 73,
        "deduped_skipped": 64,
        "superseded_flagged": 55,
        "acl_conflicts": 46,
        "failed": 37,
        "chunks_written": 2828,
    },
    "by_format": {
        "xlsx": {
            "found": 111,
            "parsed": 112,
            "ocr": 113,
            "deduped": 114,
            "superseded": 115,
            "failed": 116,
        },
        "pdf_text": {
            "found": 121,
            "parsed": 122,
            "ocr": 123,
            "deduped": 124,
            "superseded": 125,
            "failed": 126,
        },
    },
    "acl_conflicts": [
        {
            "content_sha256": "0" * 64,
            "paths": ["finance/secret_a.pdf", "leases/secret_a.pdf"],
            "resolved_groups": ["managers"],
        }
    ],
    "skipped_unsupported": [],
    "failures": [
        {"rel_path": "vendors/<b>bid & co</b>.xlsx", "reason_code": "MADE_UP_REASON"}
    ],
}


def _write_ingest(tmp_path: Path) -> Path:
    path = tmp_path / "sample-ingest-report.json"
    path.write_text(json.dumps(SAMPLE_INGEST), encoding="utf-8")
    return path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _count(block: dict) -> str:
    """The report's form of a count block, built here on its own."""
    hits = block.get("hits", block.get("count", block.get("leaks")))
    text = f"{hits} of {block['n']}"
    rate = block.get("rate")
    return text if rate is None else f"{text} ({round(rate * 100)}%)"


def _section(page: str, name: str) -> str:
    start = page.index(f'<section id="{name}"')
    return page[start : page.index("</section>", start)]


def _bearer(harness, groups: list[str]) -> dict:
    token = harness.mint_token("leasing", groups=groups)
    return {"Authorization": f"Bearer {token}"}


def test_report_html_numbers_equal_results_json(sample_results_dir, tmp_path, capsys):
    ingest_path = _write_ingest(tmp_path)
    output = tmp_path / "report.html"
    args = ["--results-dir", str(sample_results_dir)]
    args += ["--ingest-report", str(ingest_path), "--output", str(output)]
    assert render_report.main(args) == 0
    assert capsys.readouterr().out == f"REPORT_OK {output}\n"
    page = output.read_text(encoding="utf-8")
    # The same inputs give the same bytes.
    assert render_report.render(sample_results_dir, ingest_path) == page

    run0, final, held = (
        _load(sample_results_dir / name)
        for name in ("run0.json", "final_dev.json", "heldout.json")
    )
    verdict, dev = _section(page, "verdict"), _section(page, "dev")
    heldout, failures = _section(page, "heldout"), _section(page, "failures")

    # Held-out numbers are in the held-out blocks.
    summary = held["summary"]
    for key in (
        "hit_at_5",
        "answer_accuracy",
        "citation_correctness",
        "refusal_recall",
        "refusal_precision",
        "false_refusals",
        "permission_leaks",
        "stale_trap_correct",
    ):
        assert _count(summary[key]) in verdict, key
    assert _count(summary["hit_at_1"]) in heldout
    held_latency = [f"{ms:,} ms" for ms in summary["latency_ms"].values()]
    for text in held_latency:
        assert text in heldout
    for block in (*held["by_format"].values(), *held["by_role"].values()):
        for metric in block.values():
            assert _count(metric) in heldout
    for key in ("measured_at", "config_hash", "rank_fingerprint", "model"):
        assert held[key] in heldout, key

    # Dev numbers are in the dev block, and the two splits do not mix.
    for report in (run0, final):
        for key, block in report["summary"].items():
            if isinstance(block, dict) and "n" in block:
                assert _count(block) in dev, key
        for ms in report["summary"]["latency_ms"].values():
            assert f"{ms:,} ms" in dev
            assert f"{ms:,} ms" not in verdict + heldout
    for text in held_latency:
        assert text not in dev
    assert render_report.ANTHROPIC_NOT_RUN in dev

    # Each failed row is listed with the cause class from its file.
    for name, report in (("Held-out", held), ("Final dev", final), ("Run 0 dev", run0)):
        failed = [row for row in report["questions"] if row["cause_class"]]
        assert f"{name}: {len(failed)} of {len(report['questions'])} rows" in failures
        for row in failed:
            assert f'<th scope="row">{row["id"]}</th>' in failures
            assert f"<td>{row['cause_class']}</td>" in failures
    assert [row["id"] for row in held["questions"] if row["cause_class"]] == ["q31"]

    # A target with no rows fails. The red pigment is on the word FAIL only.
    assert "scanned PDFs" in verdict and "no rows" in verdict
    assert render_report.FAIL in verdict
    assert set(re.findall(r'class="fail">([^<]*)<', page)) == {"FAIL"}
    assert page.count("var(--pigment-kola)") == 1

    # The ingest ledger holds the numbers of the ingest report. Text from a
    # JSON file is escaped. The paths of an ACL conflict are not printed.
    ingest = _section(page, "ingest")
    for block in SAMPLE_INGEST["by_format"].values():
        for value in block.values():
            assert f"<td>{value}</td>" in ingest
    for key in ("found", "parsed", "ocr_applied", "failed"):
        assert f"<td>{SAMPLE_INGEST['totals'][key]}</td>" in ingest
    assert "Chunks written: 2,828. ACL conflicts: 46. Failures: 1." in ingest
    assert "vendors/&lt;b&gt;bid &amp; co&lt;/b&gt;.xlsx" in ingest
    assert "MADE_UP_REASON" in ingest
    assert "<b>" not in page and "secret_a" not in page

    # An optional Anthropic dev file adds a column and drops the "not run" line.
    paid = dict(final, model="sample-paid-model", model_backend="anthropic")
    paid_path = sample_results_dir / "dev_anthropic.json"
    paid_path.write_text(json.dumps(paid), encoding="utf-8")
    with_paid = _section(render_report.render(sample_results_dir, ingest_path), "dev")
    assert '<th scope="col">sample-paid-model</th>' in with_paid
    assert render_report.ANTHROPIC_NOT_RUN not in with_paid
    paid_path.unlink()

    # A dev file under the held-out name stops the render.
    (sample_results_dir / "heldout.json").write_text(
        json.dumps(final), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="heldout.json"):
        render_report.render(sample_results_dir, ingest_path)


def test_committed_report_html_equals_fresh_render_of_real_results():
    """The committed report cannot drift from the committed result files."""
    page = REPORT_HTML.read_text(encoding="utf-8")
    fresh = render_report.render(EVAL_DIR / "results", FIELD_DIR / "ingest-report.json")
    assert page == fresh

    # The known weak facts are on the page, read from the files.
    held = _load(EVAL_DIR / "results" / "heldout.json")
    final = _load(EVAL_DIR / "results" / "final_dev.json")
    assert _count(held["summary"]["hit_at_1"]) in _section(page, "heldout")
    failures = _section(page, "failures")
    for row in held["questions"]:
        if row["cause_class"]:
            assert f'<th scope="row">{row["id"]}</th>' in failures
            assert f"<td>{row['cause_class']}</td>" in failures
    if not final["summary"]["refusal_uniformity_pass"]:
        answered = [
            row["id"]
            for row in final["questions"]
            if row["expect"] != "answer" and not row["refused"]
        ]
        dev = _section(page, "dev")
        assert f"{render_report.FAIL} ({', '.join(answered)})" in dev


def test_report_html_has_zero_external_urls_and_local_font_files_exist():
    page = REPORT_HTML.read_text(encoding="utf-8")
    lowered = page.lower()
    for banned in ("http://", "https://", "<script", "@import", "<link", "<img"):
        assert banned not in lowered, banned
    assert not re.search(r"\b(?:src|href)\s*=", lowered)

    fonts = re.findall(r'url\("([^"]+)"\)', page)
    assert len(fonts) == 7 and len(set(fonts)) == 7
    assert page.count("url(") == 7
    for ref in fonts:
        assert re.fullmatch(r"\./fonts/[a-z0-9-]+\.woff2", ref), ref
        assert (EVAL_DIR / ref).read_bytes()[:4] == b"wOF2", ref


def test_report_html_names_gees_bend_source_tradition():
    page = REPORT_HTML.read_text(encoding="utf-8")
    grids = re.findall(r'<div class="grid [^>]*>', page)
    assert len(grids) == 2
    assert all(TITLE in grid for grid in grids)
    assert page.count("<!-- Source tradition: Gee's Bend quilts") == 2
    assert "/* Source tradition: Gee's Bend quilts" in page
    assert "grid-template-columns: 7fr 5fr" in page
    assert "grid-template-columns: 8fr 5fr" in page
    assert chr(0x2014) not in page  # no em dash


def test_ingest_report_endpoint_requires_auth_and_only_mounts_in_field_mode(
    field_test_client, mock_jwks_server, monkeypatch, tmp_path
):
    client = field_test_client
    settings = client.app.state.settings
    settings.ingest_report_path = str(_write_ingest(tmp_path))

    assert client.get(URL).status_code == 401
    garbage = {"Authorization": "Bearer not-a-jwt"}
    assert client.get(URL, headers=garbage).status_code == 401
    expired = mock_jwks_server.mint_token("managers", exp_offset_seconds=-120)
    old = client.get(URL, headers={"Authorization": f"Bearer {expired}"})
    assert old.status_code == 401
    assert "secret_a" not in old.text

    for groups in (["managers"], ["leasing", "managers"]):
        resp = client.get(URL, headers=_bearer(mock_jwks_server, groups))
        assert resp.status_code == 200, resp.text
        assert resp.json() == SAMPLE_INGEST

    settings.ingest_report_path = str(tmp_path / "missing.json")
    missing = client.get(URL, headers=_bearer(mock_jwks_server, ["managers"]))
    assert missing.status_code == 404

    # Half-written during a re-ingest, or not a JSON object: 503, not a crash.
    damaged = tmp_path / "damaged.json"
    for body in ('{"run_id": "2026', "[]"):
        damaged.write_text(body, encoding="utf-8")
        settings.ingest_report_path = str(damaged)
        resp = client.get(URL, headers=_bearer(mock_jwks_server, ["managers"]))
        assert resp.status_code == 503, body

    # Field mode off: the route does not exist, even for a signed-in user.
    monkeypatch.setenv("DOCMIND_FIELD_MODE", "false")
    app = create_app()
    assert not app.state.settings.field_mode
    local = create_access_token(
        "admin", app.state.settings.jwt_secret_key, app.state.settings.jwt_algorithm, 60
    )
    with TestClient(app) as plain:
        resp = plain.get(URL, headers={"Authorization": f"Bearer {local}"})
        assert resp.status_code == 404
        assert resp.json() == {"detail": "Not Found"}


def test_ingest_report_endpoint_denies_non_managers_with_403(
    field_test_client, mock_jwks_server, tmp_path
):
    client = field_test_client
    settings = client.app.state.settings
    present = str(_write_ingest(tmp_path))
    # The answer is the same with and without the file: a non-manager cannot
    # learn whether a report exists.
    for path in (present, str(tmp_path / "missing.json")):
        settings.ingest_report_path = path
        for groups in (["leasing"], ["maintenance"], ["leasing", "maintenance"]):
            resp = client.get(URL, headers=_bearer(mock_jwks_server, groups))
            assert resp.status_code == 403, groups
            assert resp.json() == {"detail": "Managers role required"}
