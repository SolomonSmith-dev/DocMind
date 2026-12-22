"""The gold question validator passes the live set and names each kind of fault."""

import json

import pytest

from field.eval import validate as v


@pytest.fixture
def rows():
    lines = v.DEFAULT_QUESTIONS.read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def _problems(rows, tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(map(json.dumps, rows.values())), encoding="utf-8")
    return v.validate(path, v.DEFAULT_GROUND_TRUTH, v.DEFAULT_RULES)


def test_live_questions_jsonl_validates(capsys):
    assert v.main([]) == 0
    assert capsys.readouterr().out == "VALID: 60 questions (30 dev, 30 heldout)\n"


def test_rejects_missing_must_contain(rows, tmp_path):
    rows["q01"]["must_contain"] = []
    rows["q02"]["must_contain"] = ["999,999"]
    rows["q18"]["must_contain"] = ["pet"]  # on the old pet policy too
    assert _problems(rows, tmp_path) == [
        "q01: an answer row needs must_contain and gold_sources",
        "q02: no must_contain string is on board_meeting_minutes_2025-11.pdf locator 2",
        "q18: must_contain 'pet' is also in the old version",
    ]


def test_rejects_low_scan_format_count(rows, tmp_path):
    rows["q04"]["format"] = rows["q05"]["format"] = "pdf_text"
    assert _problems(rows, tmp_path) == [
        "dev: 2 answerable pdf_scan rows, need 3 or more"
    ]


def test_rejects_deny_role_with_access(rows, tmp_path):
    rows["q02"]["role"] = "leasing"
    rows["q26"]["role"] = "managers"
    assert _problems(rows, tmp_path) == [
        "q02: role leasing may not read executive/board_meeting_minutes_2025-11.pdf",
        "q26: role managers may read finance/rent_increase_schedule_2026.pdf",
        "q26: role managers may read leases/rent_increase_schedule_2026.pdf",
    ]


def test_rejects_unbalanced_splits(rows, tmp_path):
    rows["q01"]["split"] = "heldout"
    assert _problems(rows, tmp_path) == [
        "dev: 12 single_doc rows, need 13",
        "heldout: 14 single_doc rows, need 13",
    ]
