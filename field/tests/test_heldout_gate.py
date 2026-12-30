"""T11: the held-out gate.

The default tests check the SHA-256 of the committed held-out results, run
`check_heldout_once.py` on small git repos in a temp folder, and check the
`sample_results_dir` fixture. Two tests carry the `heldout` mark and run only
with `pytest -m heldout`: the 180-run leak gate, and the refusal check on the
held-out rows with a stand-in model.

No test runs the held-out eval and no test calls a real language model.
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from field.eval import check_heldout_once, run
from field.eval.check_heldout_once import HELDOUT_JSON, HELDOUT_SHA, REPO_ROOT
from field.tests.test_leak_gate import _gate
from field.tests.test_refusal_and_versions import _assert_refusal_uniformity

FIRST_RUN = '{"split": "heldout"}\n'
CONFIG = (
    "class Settings:\n"
    "    # the window\n"
    "    session_window: int = 5\n"
    "    upload_dir: str = 'data/uploads'\n"
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_heldout_sha256_matches_file():
    raw = (REPO_ROOT / HELDOUT_JSON).read_bytes()
    recorded = (REPO_ROOT / HELDOUT_SHA).read_text(encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{64}\n", recorded)
    assert recorded.strip() == hashlib.sha256(raw).hexdigest()

    report = json.loads(raw)
    assert report["split"] == "heldout"
    assert [row["id"] for row in report["questions"]] == [
        f"q{n}" for n in range(31, 61)
    ]
    assert "fallback" not in {row["model"] for row in report["questions"]}


# --- check_heldout_once.py on temp git repos ---------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _commit(repo: Path, message: str, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def _heldout_files(body: str) -> dict[str, str]:
    return {HELDOUT_JSON: body, HELDOUT_SHA: _sha(body) + "\n"}


def _check(repo: Path, capsys) -> tuple[int, str]:
    code = check_heldout_once.main(["--repo-root", str(repo)])
    return code, capsys.readouterr().out


@pytest.fixture
def heldout_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temp git repo: the frozen config, a branch `t12` from that commit,
    then the one held-out commit on `main`."""
    # These tests commit. No git setting of the user, and no GIT_DIR of a git
    # hook that runs pytest, may point them at another repo.
    for name in [key for key in os.environ if key.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "T11 test")
    _git(repo, "config", "user.email", "t11@example.invalid")
    _commit(
        repo,
        "frozen config",
        {
            "field/eval/citations.py": "CITES = 1\n",
            "src/docmind/core/chat.py": "CHAT = 1\n",
            "src/docmind/config.py": CONFIG,
        },
    )
    _git(repo, "branch", "t12")
    _commit(repo, "held-out run", _heldout_files(FIRST_RUN))
    return repo


def test_check_heldout_once_passes_on_unfrozen_ui_and_deploy_commits(
    heldout_repo, capsys
):
    repo = heldout_repo
    passed = (0, f"HELDOUT_ONCE_OK sha256={_sha(FIRST_RUN)}\n")
    assert _check(repo, capsys) == passed

    _commit(repo, "ui", {"web/src/App.tsx": "ui\n", "README.md": "readme\n"})
    _commit(
        repo,
        "tests and ci",
        {"field/tests/test_new.py": "X = 1\n", ".github/workflows/ci.yml": "ci\n"},
    )
    assert _check(repo, capsys) == passed

    # A deploy branch that began before the held-out commit, with `main`
    # merged into it. A pull request merge in CI has this shape: the first
    # parent does not hold heldout.json.
    _git(repo, "checkout", "-q", "t12")
    _commit(
        repo,
        "deploy",
        {"Dockerfile": "FROM scratch\n", "field/deploy/README.md": "deploy\n"},
    )
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge main", "main")
    assert _check(repo, capsys) == passed


def test_check_heldout_once_fails_on_frozen_tuning_commit_after_heldout(
    heldout_repo, capsys
):
    repo = heldout_repo
    _commit(repo, "tune the prompt", {"src/docmind/core/chat.py": "CHAT = 2\n"})
    code, out = _check(repo, capsys)
    assert code == 1 and out.count("\n") == 1
    assert out.startswith("FAIL: 1 commits after the held-out commit")
    assert "frozen path" in out

    _commit(repo, "tune the citations", {"field/eval/citations.py": "CITES = 2\n"})
    code, out = _check(repo, capsys)
    assert code == 1 and out.startswith("FAIL: 2 commits after the held-out commit")


def test_check_heldout_once_passes_when_the_api_runner_or_stores_change(
    heldout_repo, capsys
):
    # The response shape, the stores and the runner are not frozen. The runner's
    # scoring is pinned by test_eval_scoring_pin.py instead.
    repo = heldout_repo
    _commit(
        repo,
        "split sources and citations",
        {
            "field/eval/run.py": "RUN = 2\n",
            "src/docmind/api/ask.py": "ASK = 2\n",
            "src/docmind/api/query.py": "QUERY = 2\n",
            "src/docmind/core/store.py": "STORE = 2\n",
            "src/docmind/core/session.py": "SESSION = 2\n",
            "src/docmind/core/auth.py": "AUTH = 2\n",
        },
    )
    assert _check(repo, capsys) == (0, f"HELDOUT_ONCE_OK sha256={_sha(FIRST_RUN)}\n")


def test_check_heldout_once_fails_when_a_frozen_setting_changes(heldout_repo, capsys):
    repo = heldout_repo
    _commit(
        repo,
        "widen the window",
        {"src/docmind/config.py": CONFIG.replace("= 5", "= 9")},
    )
    code, out = _check(repo, capsys)
    assert code == 1 and out.count("\n") == 1
    assert out.startswith("FAIL: 1 frozen settings in src/docmind/config.py differ")
    assert out.endswith("session_window\n")

    # Removing a frozen setting is a change too.
    _commit(
        repo, "drop it", {"src/docmind/config.py": "class Settings:\n    x: int = 1\n"}
    )
    code, out = _check(repo, capsys)
    assert code == 1 and "session_window" in out


def test_check_heldout_once_passes_when_other_settings_or_comments_change(
    heldout_repo, capsys
):
    repo = heldout_repo
    changed = CONFIG.replace("# the window", "# how many turns").replace(
        "upload_dir: str = 'data/uploads'",
        "upload_dir: str = 'other'\n    new_field: int = 1",
    )
    _commit(repo, "other settings", {"src/docmind/config.py": changed})
    assert _check(repo, capsys) == (0, f"HELDOUT_ONCE_OK sha256={_sha(FIRST_RUN)}\n")


def test_every_frozen_setting_is_a_field_of_the_real_settings():
    source = (REPO_ROOT / "src" / "docmind" / "config.py").read_text(encoding="utf-8")
    assert set(check_heldout_once.frozen_settings(source)) == set(
        check_heldout_once.FROZEN_SETTINGS
    )


def test_check_heldout_once_fails_on_second_heldout_commit(heldout_repo, capsys):
    repo = heldout_repo
    second = _heldout_files('{"split": "heldout", "run": 2}\n')

    # A second run that is not committed: the file no longer fits the digest.
    (repo / HELDOUT_JSON).write_text(second[HELDOUT_JSON], encoding="utf-8")
    code, out = _check(repo, capsys)
    assert code == 1 and out.count("\n") == 1
    assert out.startswith(f"FAIL: sha256 of {HELDOUT_JSON} is ")

    # A second run committed with a digest that fits.
    _commit(repo, "second held-out run", second)
    code, out = _check(repo, capsys)
    assert code == 1 and out.count("\n") == 1
    assert out.startswith(f"FAIL: {HELDOUT_JSON} is in 2 commits, need exactly 1")


def test_check_heldout_once_fails_on_second_run_hidden_by_an_ours_merge(
    heldout_repo, capsys
):
    # A side branch tunes, runs the held-out split again, then merges `main`
    # and keeps its own files. The default git history shows one run only.
    repo = heldout_repo
    _git(repo, "checkout", "-q", "t12")
    _commit(repo, "tune the prompt", {"src/docmind/core/chat.py": "CHAT = 2\n"})
    _commit(repo, "second run", _heldout_files('{"split": "heldout", "run": 2}\n'))
    _git(repo, "merge", "-q", "-s", "ours", "-m", "merge main", "main")
    code, out = _check(repo, capsys)
    assert code == 1
    assert out.startswith(f"FAIL: {HELDOUT_JSON} is in 2 commits, need exactly 1")

    # A side branch with a tuning commit and no second run, merged with `main`.
    _git(repo, "checkout", "-q", "-B", "side", "main~1")
    _commit(repo, "tune the citations", {"field/eval/citations.py": "CITES = 2\n"})
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge main", "main")
    code, out = _check(repo, capsys)
    assert code == 1 and out.startswith("FAIL: 1 commits after the held-out commit")


def test_check_heldout_once_fails_on_merge_commit_that_edits_frozen_files(
    heldout_repo, capsys
):
    # Review round 2: the tuning and the second run are inside the merge
    # commit itself, so no non-merge commit shows them.
    repo = heldout_repo
    _git(repo, "checkout", "-q", "t12")
    _commit(repo, "deploy", {"Dockerfile": "FROM scratch\n"})
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "main")
    second = _heldout_files('{"split": "heldout", "run": 2}\n')
    _commit(repo, "merge main", {"src/docmind/core/chat.py": "CHAT = 2\n", **second})
    code, out = _check(repo, capsys)
    assert code == 1 and out.count("\n") == 1
    assert out.startswith("FAIL: 3 frozen paths differ between the held-out commit")
    assert "src/docmind/core/chat.py" in out and HELDOUT_JSON in out


# --- the sample results for T14a and T15 --------------------------------------


def _keys(value):
    """The key names of a JSON object, at every depth. The values are dropped."""
    if isinstance(value, dict):
        return {key: _keys(item) for key, item in value.items()}
    return None


def test_sample_results_dir_follows_the_real_schemas(sample_results_dir):
    results = REPO_ROOT / "field" / "eval" / "results"
    for name in ("run0.json", "final_dev.json", "heldout.json", "threshold_sweep.json"):
        real = json.loads((results / name).read_text(encoding="utf-8"))
        sample = json.loads((sample_results_dir / name).read_text(encoding="utf-8"))
        assert list(sample) == list(real), name
        assert sample["split"] == real["split"], name
        if name == "threshold_sweep.json":
            assert sample["points"] and all(
                _keys(point) == _keys(real["points"][0]) for point in sample["points"]
            )
            continue
        assert sample["run_name"] == real["run_name"], name
        for key in ("summary", "config"):
            assert _keys(sample[key]) == _keys(real[key]), (name, key)
        for key in ("by_format", "by_role"):
            shape = _keys(next(iter(real[key].values())))
            assert sample[key], (name, key)
            assert all(_keys(group) == shape for group in sample[key].values())
        assert {tuple(row) for row in sample["questions"]} == {
            tuple(row) for row in real["questions"]
        }, name
        # Made up: the sample can never pass for the real results.
        assert sample["model"] == "sample-model" and sample["corpus_sha256"] == "0" * 64
        assert sample["summary"] != real["summary"], name


# --- pytest -m heldout: run once in T11, left out of the default run ----------


@pytest.mark.heldout
def test_full_180_run_leak_gate_zero_leaks_and_negative_control_fails(
    field_chroma_collection, access_rules_fixture
):
    questions = run.load_questions("dev") + run.load_questions("heldout")
    assert [q["id"] for q in questions] == [f"q{n:02d}" for n in range(1, 61)]
    rules = access_rules_fixture.rules

    # 60 questions x 3 roles, retrieval only, the access filter on.
    leaks, counts = _gate(field_chroma_collection, rules, False, questions)
    assert leaks == [], f"{len(leaks)} leaks in 180 runs: {leaks[:10]}"
    assert all(counts.values()), counts  # every role got chunks to check

    # The same 180 runs with the filter off must leak.
    control, _ = _gate(field_chroma_collection, rules, True, questions)
    assert len(control) >= 1, "the negative control found no leak"
    assert {role for role, *_ in control} <= {"leasing", "maintenance"}


@pytest.mark.heldout
def test_heldout_refusal_uniformity_passes(
    monkeypatch, field_test_client, field_chroma_collection, mock_jwks_server
):
    """The 5 refuse and 5 deny held-out rows, with Ollama replaced by a stand-in."""
    rows = [q for q in run.load_questions("heldout") if q["expect"] != "answer"]
    _assert_refusal_uniformity(monkeypatch, field_test_client, mock_jwks_server, rows)
