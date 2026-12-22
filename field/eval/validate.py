"""Check the gold questions against the corpus ground truth and the access rules.

Usage::

    python field/eval/validate.py
    python field/eval/validate.py --questions Q --ground-truth G --rules R

The defaults are found from this file's place in the repo, not from the current
directory. The script prints ``VALID: 60 questions (30 dev, 30 heldout)`` and
exits 0, or prints one line for each problem and exits 1.
"""

import argparse
import collections
import fnmatch
import json
import re
import sys
from pathlib import Path

import yaml

FIELD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = FIELD_DIR / "eval" / "questions.jsonl"
DEFAULT_GROUND_TRUTH = FIELD_DIR / "corpus" / "ground_truth_pages.json"
DEFAULT_RULES = FIELD_DIR / "access-rules.yaml"

SPLITS = ("dev", "heldout")
PER_SPLIT = 30
# Rows for each bucket in each split (design Part 1 Section 4).
BUCKETS = {
    "single_doc": 13,
    "multi_doc_table": 4,
    "stale_trap": 3,
    "refuse": 5,
    "deny": 5,
}
# Fewest answerable rows for each format in each split (ticket T3 step 2).
FORMAT_MIN = {"pdf_text": 4, "pdf_scan": 3, "docx": 3, "xlsx": 2, "eml": 2, "txt": 2}
VERSION_RE = re.compile(r"^(?P<family>.+)_v(?P<n>\d+)_\d{4}-\d{2}-\d{2}\.\w+$")


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def contains(needle: str, text: str) -> bool:
    """True when `needle` is in `text` the way the eval scores an answer.

    Case and whitespace are ignored, "1,850" equals "1850", and a number is
    never matched inside a longer number ("60" is not in "600").
    """
    needle, text = (re.sub(r"(?<=\d),(?=\d)", "", _norm(s)) for s in (needle, text))
    return re.search(rf"(?<!\d){re.escape(needle)}(?!\d)", text) is not None


def _rule_groups(rel_path: str, rules: list[dict]) -> set[str]:
    """Groups of the matching rule with the longest fixed prefix; last wins a tie."""
    best, groups = -1, set()
    for rule in rules:
        prefix = len(rule["pattern"].split("*")[0])
        if fnmatch.fnmatch(rel_path, rule["pattern"]) and prefix >= best:
            best, groups = prefix, set(rule["groups"])
    return groups


def _allowed(rel_path: str, docs: dict, access: dict) -> set[str]:
    """Groups that may read a file. Exact copies keep only the groups all allow."""
    groups = set(access["valid_groups"])
    for other, pages in docs.items():
        if pages == docs[rel_path]:
            groups &= _rule_groups(other, access["rules"])
    return groups


def _older_versions(rel_path: str, docs: dict) -> list[str]:
    this = VERSION_RE.match(rel_path)
    older = []
    for other in docs:
        match = VERSION_RE.match(other)
        if this and match and match["family"] == this["family"]:
            if int(match["n"]) < int(this["n"]):
                older.append(other)
    return older


def _check_answer(row: dict, docs: dict, access: dict) -> list[str]:
    strings = row.get("must_contain") or []
    gold = row.get("gold_sources") or []
    if not strings or not gold:
        return ["an answer row needs must_contain and gold_sources"]
    problems, pages, first_rel = [], [], None
    for source in gold:
        name, locator = source["source_filename"], source["locator"]
        # A name with no folder stands for every corpus file of that name.
        rels = [rel for rel in docs if rel == name or rel.endswith("/" + name)]
        if not rels or any(locator not in docs[rel] for rel in rels):
            problems.append(f"no ground truth for {name} locator {locator}")
            continue
        first_rel = first_rel or rels[0]
        page = docs[rels[0]][locator]
        pages.append(page)
        if not any(contains(s, page) for s in strings):
            problems.append(f"no must_contain string is on {name} locator {locator}")
        for rel in rels:
            if row["role"] not in _allowed(rel, docs, access):
                problems.append(f"role {row['role']} may not read {rel}")
    if problems:
        return problems
    for s in strings:
        if not any(contains(s, page) for page in pages):
            problems.append(f"must_contain {s!r} is on no gold page")
    if str(row["format"]).split("_")[0] != first_rel.rsplit(".", 1)[-1]:
        problems.append(f"format {row['format']} does not fit {first_rel}")
    if row["bucket"] == "stale_trap":
        older = _older_versions(first_rel, docs)
        if not older:
            problems.append(f"{first_rel} supersedes no older version")
        old_text = " ".join(p for rel in older for p in docs[rel].values())
        for s in strings:
            if contains(s, old_text):
                problems.append(f"must_contain {s!r} is also in the old version")
    return problems


def _check_no_answer(row: dict, docs: dict, access: dict) -> list[str]:
    problems = []
    if row.get("must_contain") or row.get("gold_sources"):
        problems.append("must_contain and gold_sources must be [] on this row")
    if row["bucket"] != "deny":
        return problems
    forbidden = row.get("forbidden_sources") or []
    if not forbidden:
        problems.append("a deny row needs forbidden_sources")
    for rel in forbidden:
        if rel not in docs:
            problems.append(f"forbidden source {rel} is not in the ground truth")
        elif row["role"] in _allowed(rel, docs, access):
            problems.append(f"role {row['role']} may read {rel}")
    return problems


def validate(questions: Path, ground_truth: Path, rules: Path) -> list[str]:
    """Return every problem found. An empty list means the question set is valid."""
    lines = Path(questions).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    docs = json.loads(Path(ground_truth).read_text(encoding="utf-8"))["documents"]
    access = yaml.safe_load(Path(rules).read_text(encoding="utf-8"))

    problems = []
    if len(rows) != PER_SPLIT * len(SPLITS):
        problems.append(f"{len(rows)} questions, need {PER_SPLIT * len(SPLITS)}")
    for key in ("id", "question"):
        seen = collections.Counter(_norm(str(row.get(key))) for row in rows)
        problems += [f"{key} used {n} times: {v}" for v, n in seen.items() if n > 1]

    buckets, formats = collections.Counter(), collections.Counter()
    for row in rows:
        split, bucket, role = row.get("split"), row.get("bucket"), row.get("role")
        buckets[split, bucket] += 1
        if split not in SPLITS or bucket not in BUCKETS:
            problems.append(f"{row.get('id')}: bad split {split} or bucket {bucket}")
            continue
        if role not in access["valid_groups"]:
            problems.append(f"{row.get('id')}: unknown role {role}")
            continue
        answerable = bucket not in ("refuse", "deny")
        if row.get("expect") != ("answer" if answerable else bucket):
            problems.append(f"{row.get('id')}: expect does not fit bucket {bucket}")
        if answerable:
            formats[split, row.get("format")] += 1
        check = _check_answer if answerable else _check_no_answer
        problems += [f"{row.get('id')}: {p}" for p in check(row, docs, access)]

    for split in SPLITS:
        for bucket, want in BUCKETS.items():
            if buckets[split, bucket] != want:
                have = buckets[split, bucket]
                problems.append(f"{split}: {have} {bucket} rows, need {want}")
        for fmt, least in FORMAT_MIN.items():
            if formats[split, fmt] < least:
                have = formats[split, fmt]
                problems.append(
                    f"{split}: {have} answerable {fmt} rows, need {least} or more"
                )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    args = parser.parse_args(argv)
    problems = validate(args.questions, args.ground_truth, args.rules)
    if problems:
        sys.stdout.write("\n".join(problems) + f"\nINVALID: {len(problems)} problems\n")
        return 1
    sys.stdout.write(
        f"VALID: {PER_SPLIT * len(SPLITS)} questions"
        f" ({PER_SPLIT} dev, {PER_SPLIT} heldout)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
