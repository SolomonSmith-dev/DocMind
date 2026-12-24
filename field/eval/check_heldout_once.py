"""Check that the held-out split ran one time and no frozen file changed after it.

Usage::

    python field/eval/check_heldout_once.py
    python field/eval/check_heldout_once.py --repo-root PATH

The check passes only when all three hold:

1. The SHA-256 of ``field/eval/results/heldout.json`` is the digest in
   ``field/eval/heldout.sha256``.
2. ``heldout.json`` is in exactly 1 commit.
3. No commit after that one changes a path in ``FROZEN_PATHS``, and each
   frozen path at ``HEAD`` equals the one in the held-out commit.
4. Each retrieval and answer setting in ``FROZEN_SETTINGS`` (a field of
   ``Settings`` in ``src/docmind/config.py``) is the same at ``HEAD`` as in the
   held-out commit. The other fields of that file may change.

It prints ``HELDOUT_ONCE_OK sha256=<64-hex>`` and exits 0, or prints one
``FAIL:`` line for each cause and exits 1. It needs the full git history
(``fetch-depth: 0`` in CI). It uses the standard library and ``git`` only.
"""

import argparse
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HELDOUT_JSON = "field/eval/results/heldout.json"
HELDOUT_SHA = "field/eval/heldout.sha256"
CONFIG_PATH = "src/docmind/config.py"
# A change to one of these after the held-out commit is a tuning commit.
# The files that decide what is retrieved and how an answer is made stay whole.
# The API routes, the stores, auth and the other config fields may change: the
# scoring in field/eval/run.py is pinned by field/tests/test_eval_scoring_pin.py.
FROZEN_PATHS = (
    "src/docmind/core/chat.py",
    "src/docmind/core/retrieval.py",
    "src/docmind/core/rerank.py",
    "src/docmind/core/embedding.py",
    "src/docmind/core/ingest.py",
    "field/ingest.py",
    "field/acl.py",
    "field/versioning.py",
    "field/access-rules.yaml",
    "field/llm_anthropic.py",
    "field/model_guard.py",
    "field/corpus/make_corpus.py",
    "field/corpus/manifest.json",
    "field/eval/questions.jsonl",
    "field/eval/citations.py",
    "field/eval/validate.py",  # run.py scores answers with its contains()
    HELDOUT_JSON,
    HELDOUT_SHA,
)
# The `Settings` fields in CONFIG_PATH that change what is retrieved or answered.
FROZEN_SETTINGS = (
    "chroma_collection",
    "embedding_model",
    "ollama_model",
    "low_confidence_threshold",
    "enable_rerank",
    "rerank_candidates",
    "session_window",
    "refusal_score_threshold",
    "model_backend",
    "anthropic_model",
    "corpus_manifest_path",
    "access_rules_path",
)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout


def frozen_settings(source: str) -> dict[str, str]:
    """Each FROZEN_SETTINGS field of `Settings` as code, comments dropped."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Settings":
            return {
                item.target.id: ast.unparse(item)
                for item in node.body
                if isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
                and item.target.id in FROZEN_SETTINGS
            }
    return {}


def _changed_settings(root: Path, held: str) -> list[str]:
    """The FROZEN_SETTINGS that differ between the held-out commit and HEAD."""
    try:
        before = frozen_settings(_git(root, "show", f"{held}:{CONFIG_PATH}"))
    except RuntimeError:
        return []  # no config in the held-out commit: nothing was frozen there
    try:
        after = frozen_settings(_git(root, "show", f"HEAD:{CONFIG_PATH}"))
    except RuntimeError:
        after = {}
    return sorted(
        name
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    )


def check(root: Path) -> tuple[str | None, list[str]]:
    """Return the SHA-256 of `heldout.json` and every problem found."""
    digest, problems = None, []
    try:
        digest = hashlib.sha256((root / HELDOUT_JSON).read_bytes()).hexdigest()
        recorded = (root / HELDOUT_SHA).read_text(encoding="utf-8").strip()
    except OSError as exc:
        problems.append(f"cannot read the held-out files: {exc}")
    else:
        if recorded != digest:
            problems.append(
                f"sha256 of {HELDOUT_JSON} is {digest},"
                f" but {HELDOUT_SHA} holds {recorded!r}"
            )
    try:
        # --full-history: a second run on a side branch counts, even when a
        # merge keeps only one side. --no-merges: a merge that only brings the
        # file in (a pull request merge) is not a second run. A merge commit
        # that itself edits a frozen file is caught by the diff below.
        every = ("--full-history", "--no-merges")
        commits = _git(root, "log", "--format=%H", *every, "--", HELDOUT_JSON).split()
        if len(commits) != 1:
            problems.append(
                f"{HELDOUT_JSON} is in {len(commits)} commits, need exactly 1:"
                " the held-out split runs one time"
            )
        else:
            held = commits[0]
            changed = int(
                _git(
                    root,
                    "rev-list",
                    "--count",
                    *every,
                    f"{held}..HEAD",
                    "--",
                    *FROZEN_PATHS,
                )
            )
            if changed:
                problems.append(
                    f"{changed} commits after the held-out commit {held[:7]}"
                    " change a frozen path (git log"
                    f" {held[:7]}..HEAD -- <FROZEN_PATHS> lists them)"
                )
            else:
                differ = _git(
                    root, "diff", "--name-only", held, "HEAD", "--", *FROZEN_PATHS
                ).split()
                if differ:
                    problems.append(
                        f"{len(differ)} frozen paths differ between the held-out"
                        f" commit {held[:7]} and HEAD, changed by a merge commit:"
                        f" {', '.join(differ)}"
                    )
            if settings := _changed_settings(root, held):
                problems.append(
                    f"{len(settings)} frozen settings in {CONFIG_PATH} differ from"
                    f" the held-out commit {held[:7]}: {', '.join(settings)}"
                )
    except (OSError, RuntimeError, ValueError, SyntaxError) as exc:
        problems.append(f"cannot read the git history: {exc}")
    return digest, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    digest, problems = check(args.repo_root)
    if problems:
        sys.stdout.write("".join(f"FAIL: {problem}\n" for problem in problems))
        return 1
    sys.stdout.write(f"HELDOUT_ONCE_OK sha256={digest}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
