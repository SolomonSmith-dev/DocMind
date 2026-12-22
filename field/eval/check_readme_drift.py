"""Check that the evidence table in README.md equals the result files (T15).

Usage::

    python field/eval/check_readme_drift.py
    python field/eval/check_readme_drift.py --write
    python field/eval/check_readme_drift.py --readme PATH --results-dir PATH

The table is built from ``run0.json``, ``final_dev.json`` and ``heldout.json``.
It must equal the block of ``README.md`` between the two markers, byte for
byte. Each column is read from one file. No dev count is added to a held-out
count.

It prints ``README_DRIFT_OK`` and exits 0, or prints a ``FAIL:`` line with a
unified diff and exits 1. ``--write`` puts the fresh table into the README. The
defaults are found from this file's place in the repo, not from the current
directory. It uses the standard library and ``render_report.py`` only.
"""

import argparse
import difflib
import sys
from pathlib import Path

from field.eval.render_report import count, dig, load

REPO_ROOT = Path(__file__).resolve().parents[2]
START = "<!-- FIELD_EVIDENCE_START -->"
END = "<!-- FIELD_EVIDENCE_END -->"
# Column head, result file, and the split that the file must hold.
COLUMNS = (
    ("Run 0 (dev)", "run0.json", "dev"),
    ("Final (dev)", "final_dev.json", "dev"),
    ("Held-out (run once)", "heldout.json", "heldout"),
)
COUNT_ROWS = (
    ("Page hit@5", ("summary", "hit_at_5")),
    ("Page hit@5, scanned PDFs", ("by_format", "pdf_scan", "hit_at_5")),
    ("Answer accuracy", ("summary", "answer_accuracy")),
    ("Citation correctness", ("summary", "citation_correctness")),
    ("Refusal recall", ("summary", "refusal_recall")),
    ("False refusals", ("summary", "false_refusals")),
    ("Stale-version traps correct", ("summary", "stale_trap_correct")),
    ("Permission traps leaked", ("summary", "permission_leaks")),
)


def evidence_block(results_dir: Path) -> str:
    """The two markers with the table between them. Same files, same text."""
    reports = []
    for _, name, split in COLUMNS:
        report = load(results_dir / name)
        # A file under the wrong name would put dev numbers in the held-out column.
        if report.get("split") != split:
            raise ValueError(f"{name} has split {report.get('split')!r}")
        reports.append(report)
    rows = [
        ["Metric", *(head for head, _, _ in COLUMNS)],
        ["---"] * (len(COLUMNS) + 1),
    ]
    rows += [
        [label, *(count(dig(report, path)) for report in reports)]
        for label, path in COUNT_ROWS
    ]
    rows += [
        [
            f"{key} latency",
            *(f"{report['summary']['latency_ms'][key]:,} ms" for report in reports),
        ]
        for key in ("p50", "p95")
    ]
    table = "".join("| " + " | ".join(row) + " |\n" for row in rows)
    return f"{START}\n{table}{END}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    parser.add_argument(
        "--results-dir", type=Path, default=REPO_ROOT / "field" / "eval" / "results"
    )
    parser.add_argument(
        "--write", action="store_true", help="replace the block in the README"
    )
    args = parser.parse_args(argv)
    try:
        expected = evidence_block(args.results_dir)
        readme = args.readme.read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        sys.stdout.write(f"FAIL: cannot build the evidence table: {exc!r}\n")
        return 1
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        sys.stdout.write(f"FAIL: {args.readme} needs {START} and then {END}\n")
        return 1
    end += len(END)
    if args.write:
        args.readme.write_text(readme[:start] + expected + readme[end:], "utf-8")
        sys.stdout.write(f"README_DRIFT_WRITTEN {args.readme}\n")
        return 0
    if readme[start:end] != expected:
        diff = difflib.unified_diff(
            readme[start:end].splitlines(),
            expected.splitlines(),
            "README.md",
            "result files",
            lineterm="",
        )
        sys.stdout.write(
            "FAIL: the README evidence table differs from the result files."
            " Run this script with --write.\n" + "\n".join(diff) + "\n"
        )
        return 1
    sys.stdout.write("README_DRIFT_OK\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
