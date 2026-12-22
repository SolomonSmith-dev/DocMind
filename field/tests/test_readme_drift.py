"""T15: the README evidence table, its placeholders and the seam audit.

No test calls a language model or the network. The seam test reads git.
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

from field.eval import check_readme_drift
from field.eval.check_readme_drift import END, START

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
SEAMS_MD = REPO_ROOT / "field" / "SEAMS.md"
# `[N]`, `[80]`, `[0]`: an open number of the intro paragraph. A Markdown link
# such as `[1](url)` is not one.
PLACEHOLDER = re.compile(r"\[\s*(?:N|\d[\d,.]*)\s*\](?!\()")
# Tracked paths that are not a seam and not under `field/` (design, ticket T15).
NON_SEAM_ALLOWLIST = {
    "pyproject.toml",
    "Dockerfile",
    "web/Dockerfile",
    "web/package.json",
    "web/package-lock.json",
    "web/e2e/field-auth.spec.ts",
    "web/e2e/field-ui.spec.ts",
    "docker-compose.field.yml",
    ".dockerignore",
    ".gitignore",
    ".github/workflows/ci.yml",
    "README.md",
}


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )


def test_readme_matches_results_json_with_zero_drift(capsys):
    assert check_readme_drift.main([]) == 0
    assert capsys.readouterr().out == "README_DRIFT_OK\n"


def test_readme_drift_fails_when_table_edited(tmp_path, sample_results_dir, capsys):
    text = README.read_text(encoding="utf-8")
    start, end = text.index(START), text.index(END)
    edited = re.sub(
        r"(\d+) of", lambda m: f"{int(m[1]) + 1} of", text[start:end], count=1
    )
    assert edited != text[start:end]
    copy = tmp_path / "README.md"
    copy.write_text(text[:start] + edited + text[end:], encoding="utf-8")

    assert check_readme_drift.main(["--readme", str(copy)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL:")
    assert "\n-| Page hit@5 | " in out and "\n+| Page hit@5 | " in out

    # `--write` puts the table back, and only the table.
    assert check_readme_drift.main(["--readme", str(copy), "--write"]) == 0
    assert copy.read_text(encoding="utf-8") == text
    capsys.readouterr()

    # A missing marker is a failure, in both modes.
    copy.write_text(text.replace(END, ""), encoding="utf-8")
    for extra in ([], ["--write"]):
        assert check_readme_drift.main(["--readme", str(copy), *extra]) == 1
        assert capsys.readouterr().out.startswith("FAIL:")

    # Each column comes from one file: on made-up files with 3 different
    # latencies, the held-out value is in the last column only.
    args = ["--readme", str(copy), "--results-dir", str(sample_results_dir)]
    copy.write_text(f"{START}\n{END}\n", encoding="utf-8")
    assert check_readme_drift.main([*args, "--write"]) == 0
    assert check_readme_drift.main(args) == 0
    p50 = [
        json.loads((sample_results_dir / name).read_text(encoding="utf-8"))["summary"][
            "latency_ms"
        ]["p50"]
        for _, name, _ in check_readme_drift.COLUMNS
    ]
    assert len(set(p50)) == 3
    row = " | ".join(f"{ms:,} ms" for ms in p50)
    assert f"| p50 latency | {row} |\n" in copy.read_text(encoding="utf-8")

    # A dev file under the held-out name stops the check.
    (sample_results_dir / "heldout.json").write_bytes(
        (sample_results_dir / "final_dev.json").read_bytes()
    )
    capsys.readouterr()
    assert check_readme_drift.main(args) == 1
    assert capsys.readouterr().out.startswith("FAIL:")


def test_readme_has_no_unfilled_bracket_placeholders():
    for open_number in ("[N]", "[80]", "[0]", "[ 1,234 ]"):
        assert PLACEHOLDER.search(open_number), open_number
    for fine in ("[![CI](a.svg)](b)", "[1](https://example.org)", "citations[].page"):
        assert not PLACEHOLDER.search(fine), fine
    assert PLACEHOLDER.findall(README.read_text(encoding="utf-8")) == []


def test_seams_md_matches_git_diff_and_stays_within_11_seams():
    rows = [
        line.split("|")
        for line in SEAMS_MD.read_text(encoding="utf-8").splitlines()
        if re.match(r"\| \d+ \|", line)
    ]
    assert [int(row[1]) for row in rows] == list(range(1, 12))
    seam_files = {path for row in rows for path in re.findall(r"`([^`]+)`", row[2])}
    assert len(seam_files) >= 11
    for path in seam_files:
        assert (REPO_ROOT / path).is_file(), path

    base = next(
        (
            ref
            for ref in ("origin/main", "main")
            if _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode
            == 0
        ),
        None,
    )
    if base is None:
        pytest.skip("no origin/main and no main ref: git cannot diff against main")
    diff = _git("diff", "--name-only", f"{base}...HEAD")
    assert diff.returncode == 0, diff.stderr
    changed = diff.stdout.splitlines()
    # Later branches change core code for other reasons. The audit is for the
    # change set that edits the seam list.
    if "field/SEAMS.md" not in changed:
        pytest.skip("this change set does not edit field/SEAMS.md")
    outside = [
        path
        for path in changed
        if not path.startswith("field/")
        and path not in NON_SEAM_ALLOWLIST
        and path not in seam_files
    ]
    assert outside == [], f"changed paths in no seam row of SEAMS.md: {outside}"
