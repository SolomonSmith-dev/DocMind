"""Render the static eval report (T14a): `field/eval/report.html`.

Usage:
  python field/eval/render_report.py [--results-dir PATH] [--ingest-report PATH]
                                     [--output PATH]

The output is one HTML file: inline CSS, local fonts (`./fonts/*.woff2`), no
script and no outside address. Every number is read from the JSON files when
this runs. Dev and held-out results stay in separate tables and are never
added together. Standard library only. Pass line: `REPORT_OK <output path>`.
"""

import argparse
import html
import json
import sys
from pathlib import Path

GEES_BEND_TITLE = "Layout adapted from Gee's Bend quilt block geometry"
SOURCE_TRADITION = (
    "Source tradition: Gee's Bend quilts (improvised asymmetric block grids"
    " and housetop nested frames)"
)

# The held-out targets, copied from field/customer/success.md (frozen in T1).
# The result files do not carry them. Each row: label, target as text, path to
# the count block in heldout.json, the key to compare, True for "at least"
# (False for "at most"), the limit.
TARGETS = (
    (
        "Page hit@5, overall",
        "at least 85%",
        ("summary", "hit_at_5"),
        "rate",
        True,
        0.85,
    ),
    (
        "Page hit@5, scanned PDFs",
        "at least 70%",
        ("by_format", "pdf_scan", "hit_at_5"),
        "rate",
        True,
        0.70,
    ),
    (
        "Answer accuracy",
        "at least 75%",
        ("summary", "answer_accuracy"),
        "rate",
        True,
        0.75,
    ),
    (
        "Citation correctness",
        "at least 80% of the correct answers",
        ("summary", "citation_correctness"),
        "rate",
        True,
        0.80,
    ),
    (
        "Refusal recall",
        "at least 80%",
        ("summary", "refusal_recall"),
        "rate",
        True,
        0.80,
    ),
    (
        "Refusal precision",
        "at least 80%",
        ("summary", "refusal_precision"),
        "rate",
        True,
        0.80,
    ),
    (
        "Permission traps leaked",
        "0",
        ("summary", "permission_leaks"),
        "leaks",
        False,
        0,
    ),
    (
        "Stale-version traps",
        "at least 2 of 3",
        ("summary", "stale_trap_correct"),
        "hits",
        True,
        2,
    ),
)

# The full leak gate is a test, not a result file, so this report prints no
# count for it. Source of the text: field/customer/success.md (hard gate 1)
# and the section "The heldout tests" of field/eval/RESULTS.md.
FULL_LEAK_GATE_TEXT = (
    "Full leak gate: the test pytest -m heldout (60 questions times 3 roles"
    " = 180 retrieval runs). Its result line is in RESULTS.md."
)
ANTHROPIC_NOT_RUN = "Anthropic: not run. No spend approved."

FORMAT_LABELS = {
    "pdf_text": "Text PDF",
    "pdf_scan": "Scanned PDF",
    "docx": "DOCX",
    "eml": "EML",
    "xlsx": "XLSX",
    "txt": "TXT",
}
RATE_METRICS = (
    ("Page hit@5", "hit_at_5"),
    ("Page hit@1", "hit_at_1"),
    ("Answer accuracy", "answer_accuracy"),
    ("Citation correctness", "citation_correctness"),
    ("Refusal recall", "refusal_recall"),
    ("Refusal precision", "refusal_precision"),
    ("False refusals", "false_refusals"),
    ("Stale traps correct", "stale_trap_correct"),
)
BREAKDOWN_METRICS = (
    ("Hit@5", "hit_at_5"),
    ("Hit@1", "hit_at_1"),
    ("Answers correct", "answer_correct"),
)
FACTS = (
    ("Run name", "run_name"),
    ("Split", "split"),
    ("Measured", "measured_at"),
    ("Model", "model"),
    ("Backend", "model_backend"),
    ("Refusal cutoff", "refusal_score_threshold"),
    ("Low Power Mode", "low_power_mode"),
    ("Config hash", "config_hash"),
    ("Rank fingerprint", "rank_fingerprint"),
    ("Run time, s", "duration_s"),
    ("Existing tests", "existing_test_count"),
)
FONTS = (
    ("Newsreader", 400, "newsreader-latin-400-normal"),
    ("Newsreader", 600, "newsreader-latin-600-normal"),
    ("IBM Plex Sans", 400, "ibm-plex-sans-latin-400-normal"),
    ("IBM Plex Sans", 500, "ibm-plex-sans-latin-500-normal"),
    ("IBM Plex Sans", 600, "ibm-plex-sans-latin-600-normal"),
    ("IBM Plex Mono", 400, "ibm-plex-mono-latin-400-normal"),
    ("IBM Plex Mono", 500, "ibm-plex-mono-latin-500-normal"),
)

# House tokens: the values of the design, Part 1 Section 8. Every raw color
# of the page is in these two blocks.
LIGHT_TOKENS = """\
  --font-display: "Newsreader", Georgia, serif;
  --font-body: "IBM Plex Sans", -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
  --text-xs: .8125rem; --text-sm: .875rem; --text-base: 1.0625rem;
  --text-lg: 1.25rem; --text-xl: 1.625rem;
  --text-2xl: clamp(1.875rem, 3.2vw, 2.25rem);
  --text-3xl: clamp(2.25rem, 5vw, 3.25rem);
  --space-1: .5rem; --space-2: 1rem; --space-3: 1.5rem; --space-4: 2rem;
  --space-6: 3rem; --space-8: 4rem;
  --container: 68rem; --measure: 40rem; --radius: 10px;
  --ease: cubic-bezier(.2,.6,.2,1);
  /* light (default) */
  --bg: #F7F6F2; --surface: #FFFFFF; --surface-2: #EFEDE6;
  --text: #161614; --text-2: #55554F; --text-3: #6E6D66;
  --border: #E2DFD6; --border-strong: #CBC7BB;
  --accent: #1E5B47; --accent-hover: #164535; --accent-soft: #E3EEE8;
  --on-accent: #FFFFFF; --live: #23935F;
  /* A3sthetic pigments (light) */
  --pigment-indigo: #2B3F7A; --pigment-kola: #A3321F; --pigment-mudcloth: #6B4527;
  --pigment-ndebele-blue: #1F5FA8; --pigment-ochre: #A8701A;
  --pigment-ndebele-yellow: #D9A520;
"""
DARK_TOKENS = """\
  --bg: #111210; --surface: #181A17; --surface-2: #20221F;
  --text: #ECEBE5; --text-2: #B0AFA7; --text-3: #93928A;
  --border: #2B2D29; --border-strong: #3B3E39;
  --accent: #8BCFB2; --accent-hover: #A8DEC6; --accent-soft: #1C2C25;
  --on-accent: #0E1A15; --live: #4CC38A;
  --pigment-indigo: #8EA2E0; --pigment-kola: #E88A73; --pigment-mudcloth: #C9A07C;
  --pigment-ndebele-blue: #7FB0EA; --pigment-ochre: #E0AE5A;
  --pigment-ndebele-yellow: #F0CB5E;
"""
RULES = """\
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font-family: var(--font-body); font-size: var(--text-base); line-height: 1.5;
}
.page { max-width: var(--container); margin: 0 auto; padding: var(--space-4); }
h1, h2 { font-family: var(--font-display); font-weight: 600; line-height: 1.15; }
h1 { font-size: var(--text-3xl); margin: 0 0 var(--space-2); }
h2 { font-size: var(--text-xl); margin: 0 0 var(--space-2); }
p { margin: 0 0 var(--space-2); max-width: var(--measure); }
.label { font-size: var(--text-sm); font-weight: 500; margin: 0; }
.note { color: var(--text-2); font-size: var(--text-sm); }
.wrap { overflow-wrap: anywhere; }
.big {
  font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: var(--text-2xl); font-weight: 500; line-height: 1.2;
  margin: 0 0 var(--space-1);
}
/* Housetop frame: a strong outer line and a second line set in by one step. */
.housetop {
  border: 1px solid var(--border-strong); padding: var(--space-1);
  background: var(--surface); margin: var(--space-3) 0;
}
.housetop > .inner { border: 1px solid var(--border); }
.strip {
  border: 1px solid var(--border-strong); background: var(--surface);
  margin: var(--space-3) 0;
}
/* Uneven strips: the two blocks of a row never share a width. */
.grid { display: grid; }
.g75 { grid-template-columns: 7fr 5fr; }
.g85 { grid-template-columns: 8fr 5fr; }
.block { min-width: 0; padding: var(--space-3); }
.block + .block { border-left: 1px solid var(--border); }
.plain { border-top: 1px solid var(--border-strong); padding: var(--space-3) 0 0; }
.scroll { overflow-x: auto; margin: 0 0 var(--space-3); }
.scroll:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { border-collapse: collapse; width: 100%; font-size: var(--text-sm); }
caption { text-align: left; font-weight: 600; padding: 0 0 var(--space-1); }
th, td {
  text-align: left; vertical-align: top; padding: var(--space-1);
  border-bottom: 1px solid var(--border);
}
thead th {
  color: var(--text-2); font-size: var(--text-xs); font-weight: 500;
  border-bottom: 1px solid var(--border-strong);
}
tbody th { font-weight: 400; }
td { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
th .note { display: block; font-size: var(--text-xs); }
.fail { color: var(--pigment-kola); font-weight: 500; }
@media (max-width: 768px) {
  .page { padding: var(--space-3) var(--space-2); }
  .g75, .g85 { grid-template-columns: 1fr; }
  .block { padding: var(--space-2); }
  .block + .block { border-left: 0; border-top: 1px solid var(--border); }
}
"""
CSS = (
    f"/* {SOURCE_TRADITION} */\n"
    f":root {{\n{LIGHT_TOKENS}}}\n"
    "@media (prefers-color-scheme: dark) {\n"
    f':root:not([data-theme="light"]) {{\n{DARK_TOKENS}}}\n'
    "}\n"
    f':root[data-theme="dark"] {{\n{DARK_TOKENS}}}\n'
    + "".join(
        f'@font-face {{ font-family: "{family}"; font-style: normal;'
        f" font-weight: {weight}; font-display: swap;"
        f' src: url("./fonts/{name}.woff2") format("woff2"); }}\n'
        for family, weight, name in FONTS
    )
    + RULES
)
PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DocMind Field eval report</title>
<style>
{css}</style>
</head>
<body>
<main class="page">
{body}</main>
</body>
</html>
"""
FAIL = '<strong class="fail">FAIL</strong>'


def esc(value: object) -> str:
    return html.escape(str(value))


def show(value: object) -> str:
    """One JSON value as escaped text. A flag reads on or off."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "on" if value else "off"
    return esc(f"{value:,}" if isinstance(value, int) else value)


def count(block: dict | None) -> str:
    """`19 of 20 (95%)` from a count block of a results file."""
    if not block:
        return "no rows"
    hits = next(block[key] for key in ("hits", "count", "leaks") if key in block)
    text = f"{hits:,} of {block['n']:,}"
    rate = block.get("rate")
    return text if rate is None else f"{text} ({rate * 100:.0f}%)"


def cost(report: dict) -> str:
    value = f"{report['summary']['cost_usd_per_question']:.6f}"
    return "$" + value.rstrip("0").rstrip(".")


def verdict(ok: bool) -> str:
    return "PASS" if ok else FAIL


def dig(data: object, path: tuple[str, ...]) -> dict | None:
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    return data


def format_label(code: str | None) -> str:
    return "none" if code is None else esc(FORMAT_LABELS.get(code, code))


def by_format_order(blocks: dict) -> list[tuple[str, dict]]:
    """Known formats in the order of the design, then any other, by name."""
    order = list(FORMAT_LABELS)
    return sorted(
        blocks.items(),
        key=lambda item: (
            order.index(item[0]) if item[0] in order else len(order),
            item[0],
        ),
    )


def table(caption: str, head: list[str], rows: list[list[str]]) -> str:
    """A captioned table in a scroll region. Every cell is HTML: escape first."""
    cap = esc(caption)
    head_html = "".join(f'<th scope="col">{cell}</th>' for cell in head)
    body = "".join(
        f'<tr><th scope="row">{row[0]}</th>'
        + "".join(f"<td>{cell}</td>" for cell in row[1:])
        + "</tr>\n"
        for row in rows
    )
    return (
        f'<div class="scroll" role="region" tabindex="0" aria-label="{cap}">\n'
        f"<table>\n<caption>{cap}</caption>\n"
        f"<thead><tr>{head_html}</tr></thead>\n"
        f"<tbody>\n{body}</tbody>\n</table>\n</div>\n"
    )


def block_grid(css_class: str, left: str, right: str) -> str:
    return (
        f"<!-- {SOURCE_TRADITION} -->\n"
        f'<div class="grid {css_class}" title="{GEES_BEND_TITLE}">\n'
        f'<div class="block">\n{left}</div>\n'
        f'<div class="block">\n{right}</div>\n'
        "</div>\n"
    )


def not_uniform_ids(report: dict) -> str:
    """The refuse and deny rows that were answered or flagged as not uniform."""
    return ", ".join(
        row["id"]
        for row in report["questions"]
        if row["expect"] != "answer"
        and (not row["refused"] or row.get("uniform_payload") is False)
    )


def uniformity_cell(report: dict) -> str:
    if report["summary"]["refusal_uniformity_pass"]:
        return "PASS"
    ids = not_uniform_ids(report)
    return f"{FAIL} ({esc(ids)})" if ids else FAIL


def leaks_cell(report: dict) -> str:
    block = report["summary"]["permission_leaks"]
    return count(block) if block["leaks"] == 0 else f"{count(block)} {FAIL}"


def what_failed(row: dict) -> str:
    """Why a row counts as failed, from its own flags. Empty when it passed."""
    refused = bool(row["refused"])
    if row["expect"] == "answer":
        checks = (
            (refused, "refused"),
            (not row["hit_at_5"], "gold source not in the top 5"),
            (not refused and not row["answer_correct"], "wrong answer"),
            (not refused and not row["citation_correct"], "wrong or no citation"),
        )
    elif row["expect"] == "refuse":
        checks = ((not refused, "answered, not refused"),)
    else:
        checks = (
            (row["leaked"], "leaked"),
            (not refused, "not refused"),
            (refused and row.get("uniform_payload") is False, "refusal not uniform"),
        )
    return ", ".join(text for bad, text in checks if bad)


def verdict_section(held: dict) -> str:
    summary = held["summary"]
    left = (
        "<h2>Leaks and refusals, held-out</h2>\n"
        '<p class="label">Permission traps leaked</p>\n'
        f'<p class="big">{leaks_cell(held)}</p>\n'
        f'<p class="note">{FULL_LEAK_GATE_TEXT}</p>\n'
        '<p class="label">Refusal recall</p>\n'
        f'<p class="big">{count(summary["refusal_recall"])}</p>\n'
        '<p class="note">Out-of-corpus questions that were refused.'
        f" False refusals: {count(summary['false_refusals'])}.</p>\n"
    )
    rows, targets_passed = [], 0
    for label, target, path, key, at_least, limit in TARGETS:
        block = dig(held, path)
        value = (block or {}).get(key)
        # No rows or no rate is a fail: a target is never passed by default.
        ok = value is not None and (value >= limit if at_least else value <= limit)
        targets_passed += ok
        rows.append(
            [
                f'{esc(label)} <span class="note">Target: {esc(target)}</span>',
                count(block),
                verdict(ok),
            ]
        )
    fallback = sum(row["model"] == "fallback" for row in held["questions"])
    uniform = summary["refusal_uniformity_pass"]
    ids = not_uniform_ids(held)
    gates = (
        (
            "Refusal uniformity",
            "uniform" if uniform else esc(f"not uniform ({ids})"),
            uniform,
        ),
        (
            "No silent fallback",
            f"{fallback:,} of {len(held['questions']):,} rows used the fallback",
            fallback == 0,
        ),
    )
    for label, value, ok in gates:
        rows.append(
            [f'{label} <span class="note">Hard gate</span>', value, verdict(ok)]
        )
    gates_passed = sum(ok for _, _, ok in gates)
    right = (
        "<h2>Target gates, held-out</h2>\n"
        + table("Targets and hard gates", ["Target", "Held-out", "Result"], rows)
        + f"<p>Targets passed: {targets_passed} of {len(TARGETS)}."
        f" Hard gates passed: {gates_passed} of {len(gates)}.</p>\n"
        '<p class="note">Not computed in this report: the full leak gate and the'
        " held-out-once gate. RESULTS.md has both.</p>\n"
    )
    return (
        '<section id="verdict" class="housetop">\n<div class="inner">\n'
        + block_grid("g75", left, right)
        + "</div>\n</section>\n"
    )


def points(before: dict, after: dict) -> str:
    """The change of a rate in percentage points, as text."""
    if before.get("rate") is None or after.get("rate") is None:
        return ""
    return f"{round((after['rate'] - before['rate']) * 100):+d} pts"


def facts_table(caption: str, runs: list[tuple[str, dict]]) -> str:
    rows = [[label, *(show(run.get(key)) for _, run in runs)] for label, key in FACTS]
    rows.append(["Questions", *(show(len(run["questions"])) for _, run in runs)])
    hashes = "".join(
        f'<p class="note wrap">Corpus SHA-256, {esc(name)}:'
        f" {show(run.get('corpus_sha256'))}</p>\n"
        for name, run in runs
    )
    return table(caption, ["Fact", *(esc(name) for name, _ in runs)], rows) + hashes


def dev_section(run0: dict, final: dict, anthropic: dict | None) -> str:
    before, after = run0["summary"], final["summary"]
    rows = [
        [label, count(before[key]), count(after[key]), points(before[key], after[key])]
        for label, key in RATE_METRICS
    ]
    leak_change = (
        after["permission_leaks"]["leaks"] - before["permission_leaks"]["leaks"]
    )
    rows.append(
        ["Permission leaks", leaks_cell(run0), leaks_cell(final), f"{leak_change:+d}"]
    )
    rows.append(
        ["Refusal uniformity", uniformity_cell(run0), uniformity_cell(final), ""]
    )
    for label, key in (("p50 latency", "p50"), ("p95 latency", "p95")):
        a, b = before["latency_ms"][key], after["latency_ms"][key]
        rows.append([label, f"{a:,} ms", f"{b:,} ms", f"{b - a:+,} ms"])
    left = (
        "<h2>Run 0 to final dev</h2>\n"
        + table(
            "Run 0 and final, dev split only",
            ["Metric", "Run 0, dev", "Final, dev", "Change"],
            rows,
        )
        + '<p class="note">In brackets after FAIL: the refuse and deny rows that'
        " were answered or did not return the fixed refusal.</p>\n"
        + facts_table("Dev run facts", [("Run 0", run0), ("Final dev", final)])
    )
    runs = [final] + ([anthropic] if anthropic else [])
    measures = (
        ("Backend", lambda run: show(run.get("model_backend"))),
        ("Answer accuracy", lambda run: count(run["summary"]["answer_accuracy"])),
        (
            "Citation correctness",
            lambda run: count(run["summary"]["citation_correctness"]),
        ),
        ("p50 latency", lambda run: f"{run['summary']['latency_ms']['p50']:,} ms"),
        ("p95 latency", lambda run: f"{run['summary']['latency_ms']['p95']:,} ms"),
        ("Cost per question", cost),
        ("Low Power Mode", lambda run: show(run.get("low_power_mode"))),
    )
    right = "<h2>Model tradeoff</h2>\n" + table(
        "Model tradeoff, dev split only",
        ["Measure", *(show(run.get("model")) for run in runs)],
        [[label, *(value(run) for run in runs)] for label, value in measures],
    )
    if anthropic is None:
        right += f'<p class="note">{ANTHROPIC_NOT_RUN}</p>\n'
    return (
        '<section id="dev" class="strip">\n'
        + block_grid("g85", left, right)
        + "</section>\n"
    )


def breakdown_table(caption: str, first: str, items: list[tuple[str, dict]]) -> str:
    return table(
        caption,
        [first, *(label for label, _ in BREAKDOWN_METRICS)],
        [
            [name, *(count(block.get(key)) for _, key in BREAKDOWN_METRICS)]
            for name, block in items
        ],
    )


def heldout_section(held: dict) -> str:
    summary = held["summary"]
    latency = summary["latency_ms"]
    recorded = [
        ["Page hit@1", count(summary["hit_at_1"])],
        ["False refusals", count(summary["false_refusals"])],
        ["p50 latency", f"{latency['p50']:,} ms"],
        ["p95 latency", f"{latency['p95']:,} ms"],
        ["Cost per question", cost(held)],
    ]
    return (
        '<section id="heldout" class="plain">\n'
        "<h2>Held-out split, run once on the frozen config</h2>\n"
        '<p class="note">Answerable rows only in the two tables by format and'
        " by role. No dev count is in this section.</p>\n"
        + breakdown_table(
            "Held-out by format",
            "Format",
            [
                (format_label(code), block)
                for code, block in by_format_order(held["by_format"])
            ],
        )
        + breakdown_table(
            "Held-out by role",
            "Role",
            [(esc(role), block) for role, block in held["by_role"].items()],
        )
        + table("Held-out, recorded with no target", ["Metric", "Held-out"], recorded)
        + facts_table("Held-out run facts", [("held-out", held)])
        + "</section>\n"
    )


def failures_section(runs: list[tuple[str, dict]]) -> str:
    out = (
        '<section id="failures" class="plain">\n'
        "<h2>Failed rows and cause classes</h2>\n"
        '<p class="note">An answerable row fails with no hit@5, a wrong answer'
        " or a wrong citation. A refuse row fails when it is answered. A deny row"
        " fails when it leaks or is not refused. The cause class is the one the"
        " runner wrote. A deny row gets none.</p>\n"
    )
    for name, report in runs:
        rows = [
            [
                esc(row["id"]),
                esc(row["role"]),
                esc(row["bucket"]),
                format_label(row["format"]),
                esc(what_failed(row)),
                esc(row["cause_class"] or "none recorded"),
            ]
            for row in report["questions"]
            if what_failed(row)
        ]
        total = f"{len(rows)} of {len(report['questions'])} rows failed"
        if rows:
            out += table(
                f"{name}: {total}",
                ["Row", "Role", "Bucket", "Format", "What failed", "Cause class"],
                rows,
            )
        else:
            out += f"<p>{esc(name)}: {total}.</p>\n"
    return out + "</section>\n"


def ingest_section(ingest: dict, run0: dict) -> str:
    totals = ingest["totals"]
    run0_failed = run0["ingest"]["failed_by_format"]
    keys = ("found", "parsed", "ocr", "deduped", "superseded", "failed")
    rows = [
        [
            format_label(code),
            *(show(block[key]) for key in keys),
            show(run0_failed.get(code, 0)),
        ]
        for code, block in by_format_order(ingest["by_format"])
    ]
    total_keys = (
        "found",
        "parsed",
        "ocr_applied",
        "deduped_skipped",
        "superseded_flagged",
        "failed",
    )
    rows.append(
        [
            "Total",
            *(show(totals[key]) for key in total_keys),
            show(sum(run0_failed.values())),
        ]
    )
    failures = ingest["failures"]
    out = (
        '<section id="ingest" class="plain">\n'
        "<h2>What the drop contained</h2>\n"
        + table(
            "Field ingest by format",
            [
                "Format",
                "Found",
                "Parsed",
                "OCR",
                "Deduped",
                "Superseded",
                "Failed",
                "Failed in Run 0",
            ],
            rows,
        )
        + f"<p>Chunks written: {show(totals['chunks_written'])}."
        f" ACL conflicts: {show(totals['acl_conflicts'])}."
        f" Failures: {show(len(failures))}.</p>\n"
        f'<p class="note wrap">Ingest run {show(ingest.get("run_id"))}.'
        f" Scan text source: {show(ingest.get('scan_text_source'))}.</p>\n"
    )
    if failures:
        out += table(
            "Ingest failures",
            ["File", "Reason code"],
            [[esc(f["rel_path"]), esc(f["reason_code"])] for f in failures],
        )
    return out + "</section>\n"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def render(results_dir: Path, ingest_report: Path) -> str:
    """The whole report as one HTML string. Same inputs, same bytes."""
    run0 = load(results_dir / "run0.json")
    final = load(results_dir / "final_dev.json")
    held = load(results_dir / "heldout.json")
    anthropic_path = results_dir / "dev_anthropic.json"
    anthropic = load(anthropic_path) if anthropic_path.is_file() else None
    # A file under the wrong name would put dev numbers in a held-out table.
    for name, report, split in (
        ("run0.json", run0, "dev"),
        ("final_dev.json", final, "dev"),
        ("heldout.json", held, "heldout"),
        ("dev_anthropic.json", anthropic, "dev"),
    ):
        if report is not None and report.get("split") != split:
            raise SystemExit(f"FAIL: {name} has split {report.get('split')!r}")
    body = (
        "<header>\n"
        '<p class="note">DocMind Field eval report. Harbor Ridge is a simulated'
        " customer.</p>\n"
        "<h1>Is it safe to hand over?</h1>\n"
        f"<p>The held-out split was measured at {show(held.get('measured_at'))}"
        f" with {show(held.get('model'))} ({show(held.get('model_backend'))})."
        " The targets are graded on the held-out split only. Dev results are in"
        " their own tables and are never added to held-out results.</p>\n"
        "</header>\n"
        + verdict_section(held)
        + dev_section(run0, final, anthropic)
        + heldout_section(held)
        + failures_section(
            [("Held-out", held), ("Final dev", final), ("Run 0 dev", run0)]
        )
        + ingest_section(load(ingest_report), run0)
        + f'<footer class="plain">\n<p class="note">{GEES_BEND_TITLE}.'
        " Built by field/eval/render_report.py from the files in"
        " field/eval/results and from field/ingest-report.json.</p>\n</footer>\n"
    )
    return PAGE.format(css=CSS, body=body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the static eval report.")
    parser.add_argument("--results-dir", type=Path, default=Path("field/eval/results"))
    parser.add_argument(
        "--ingest-report", type=Path, default=Path("field/ingest-report.json")
    )
    parser.add_argument("--output", type=Path, default=Path("field/eval/report.html"))
    args = parser.parse_args(argv)
    args.output.write_text(
        render(args.results_dir, args.ingest_report), encoding="utf-8"
    )
    sys.stdout.write(f"REPORT_OK {args.output}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
