"""T9: refusals that look the same, and old file versions.

No test calls a real language model or the network. The model is a stand-in
that returns the text a test gives it.
"""

import argparse
import dataclasses
import inspect
import json
import os
from pathlib import Path

import pytest

from docmind.api import ask as ask_router
from docmind.config import Settings
from docmind.core import chat
from docmind.core.chat import (
    UNIFORM_REFUSAL_TEXT,
    LLMUnavailableError,
    _is_refusal_response,
    build_prompt,
    compute_confidence,
    generate_answer,
)
from docmind.core.retrieval import RetrievalResult
from docmind.core.session import session_store
from field.eval import run
from field.tests._ingest_fixtures import FIELD_COLLECTION
from field.versioning import wants_historical_version

PET_V1 = "pet_policy_v1_2025-03-01.pdf"
PET_V2 = "pet_policy_v2_2026-01-15.pdf"
# Every field of a refusal. `session_id` is the one field that may differ.
FIXED = {
    "answer": UNIFORM_REFUSAL_TEXT,
    "citations": [],
    "model": "none",
    "chunks_used": 0,
    "confidence": 0.1,
    "low_confidence": True,
    "refused": True,
    "input_tokens": None,
    "output_tokens": None,
}
# The same refusal as /api/ask sends it: Sources and citations are both empty.
FIXED_BODY = {**FIXED, "sources": []}
PARAPHRASES = [
    UNIFORM_REFUSAL_TEXT,
    f"  {UNIFORM_REFUSAL_TEXT.upper()}\nConfidence: 2/10",
    "REFUSE: the chunks say nothing about this.",
    "I'm unable to find an answer in the provided context.",
    "I could not find the answer in the provided documents.",
    "The documents do not contain this information.",
    "The provided context doesn't mention a fitness center.",
    "That is not mentioned in the provided documents.",
    "No relevant information found.",
    "I do not have access to that.",
    f"<think>It is on page 2 of {PET_V2}.</think>\nThe documents do not mention it.",
    "<think>The answer is not there, so I stop",  # a cut-off thinking block
]


def _chunk(score: float = 0.9, **fields) -> RetrievalResult:
    values = {
        "text": "A dog costs $45 a month.",
        "page_number": 2,
        "score": score,
        "doc_id": "d1",
        "source_filename": PET_V2,
        "chunk_index": 0,
    }
    return RetrievalResult(**{**values, **fields})


def _fake_ollama(monkeypatch, reply):
    """Replace the Ollama client. `reply` is a string or a function of the
    chat arguments. Returns the list of chat arguments, one per call."""
    calls = []

    class Client:
        def __init__(self, **_):
            pass

        def chat(self, **kwargs):
            calls.append(kwargs)
            text = reply(kwargs) if callable(reply) else reply
            return {
                "message": {"content": text},
                "prompt_eval_count": 11,
                "eval_count": 7,
            }

    monkeypatch.setattr(chat.ollama_lib, "Client", Client)
    return calls


def _no_ollama(monkeypatch, error: Exception | None = None):
    """Any use of the Ollama client fails the test, or raises `error`."""

    def client(**_):
        if error:
            raise error
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(chat.ollama_lib, "Client", client)


def _headers(harness, role: str) -> dict:
    return {"Authorization": f"Bearer {harness.mint_token(role)}"}


def _body(response) -> dict:
    assert response.status_code == 200, response.text
    return {k: v for k, v in response.json().items() if k != "session_id"}


def _dev_questions(*expects: str) -> list[dict]:
    return [q for q in run.load_questions("dev") if q["expect"] in expects]


def test_pre_llm_refusal_skips_ollama_and_returns_fixed_payload(monkeypatch):
    _no_ollama(monkeypatch)

    # No chunk, or a top chunk under the cutoff: the fixed payload, no model.
    for chunks in ([], [_chunk(0.30), _chunk(0.29)]):
        result = generate_answer(
            "q?", chunks, field_mode=True, refusal_score_threshold=0.5
        )
        assert dataclasses.asdict(result) == FIXED

    # With no cutoff given, the cutoff is Settings().refusal_score_threshold.
    cutoff = Settings().refusal_score_threshold
    below = generate_answer("q?", [_chunk(cutoff - 0.01)], field_mode=True)
    assert dataclasses.asdict(below) == FIXED
    calls = _fake_ollama(monkeypatch, "It is $45.")
    kept = generate_answer("q?", [_chunk(cutoff + 0.01)], field_mode=True)
    assert len(calls) == 1 and not kept.refused

    # The cutoff is one config field. No number for it sits in core/chat.py.
    assert isinstance(Settings.model_fields["refusal_score_threshold"].default, float)
    assert "0.35" not in inspect.getsource(chat)


def test_qwen3_field_mode_passes_think_false_and_strips_think_blocks(monkeypatch):
    answer = f"The monthly dog fee is $45 [{PET_V2}, p.2]."
    thought = "<think>\nI could not find... Confidence: 1/10\n</think>\n\n"
    reply = f"{thought}{answer}\nConfidence: 9/10"
    calls = _fake_ollama(monkeypatch, reply)
    chunks = [_chunk(0.9)]

    result = generate_answer(
        "q?", chunks, model="qwen3:14b", field_mode=True, refusal_score_threshold=0.3
    )

    assert calls[0]["think"] is False
    assert result.answer == answer and not result.refused
    # The confidence line comes from the text after the think block.
    assert result.confidence == compute_confidence(chunks, 5, "Confidence: 9/10")
    assert (result.model, result.input_tokens, result.output_tokens) == (
        "qwen3:14b",
        11,
        7,
    )
    assert [c.source_filename for c in result.citations] == [PET_V2]

    # Off field mode nothing changes: no `think` argument, the text is kept.
    calls.clear()
    plain = generate_answer("q?", chunks, model="qwen3:14b")
    assert "think" not in calls[0]
    assert plain.answer.startswith("<think>") and plain.input_tokens is None


def test_cited_answer_with_caveat_is_not_falsely_refused(monkeypatch):
    cited = (
        f"The dog fee is $45 a month [{PET_V2}, p.2]. "
        "The documents do not mention a fee for cats."
    )
    assert not _is_refusal_response(cited, [PET_V2])
    # A file name near a page token counts as a citation too.
    loose = f"On page 2 of {PET_V2}: $45. I could not find the cat fee."
    assert not _is_refusal_response(loose, [PET_V2])
    # The same caveat with no citation is a refusal.
    assert _is_refusal_response(
        "The documents do not mention a fee for cats.", [PET_V2]
    )
    # The exact text and the REFUSE: prefix count even next to a citation.
    assert _is_refusal_response(UNIFORM_REFUSAL_TEXT, [PET_V2])
    assert _is_refusal_response(f"REFUSE: not there [{PET_V2}, p.2]", [PET_V2])

    _fake_ollama(monkeypatch, f"{cited}\nConfidence: 7/10")
    result = generate_answer(
        "q?",
        [_chunk(0.9)],
        model="qwen3:14b",
        field_mode=True,
        refusal_score_threshold=0.3,
    )
    assert not result.refused and result.answer == cited
    assert result.chunks_used == 1 and result.model == "qwen3:14b"


def test_post_llm_paraphrased_refusal_normalizes_to_identical_fixed_payload(
    monkeypatch,
):
    for reply in PARAPHRASES:
        _fake_ollama(monkeypatch, reply)
        result = generate_answer(
            "q?",
            [_chunk(0.9), _chunk(0.8, page_number=3)],
            model="qwen3:14b",
            field_mode=True,
            refusal_score_threshold=0.3,
        )
        assert dataclasses.asdict(result) == FIXED, reply


def test_field_mode_ollama_failure_returns_503_not_fallback_chunks(
    monkeypatch, field_test_client, field_chroma_collection, mock_jwks_server
):
    _no_ollama(monkeypatch, ConnectionError("no Ollama in tests"))
    chunks = [_chunk(0.9)]
    with pytest.raises(LLMUnavailableError):
        generate_answer("q?", chunks, field_mode=True, refusal_score_threshold=0.3)
    # Off field mode the raw chunks still come back (tests/test_ask.py).
    assert generate_answer("q?", chunks).model == "fallback"

    settings = field_test_client.app.state.settings
    settings.chroma_collection = FIELD_COLLECTION
    settings.refusal_score_threshold = 0.0  # let the question reach the model
    response = field_test_client.post(
        "/api/ask",
        json={"question": "What is the pet policy?"},
        headers=_headers(mock_jwks_server, "leasing"),
    )
    assert response.status_code == 503, response.text
    assert "fallback" not in response.text and "pet" not in response.text.lower()


def test_refusal_uniformity_deny_equals_out_of_corpus_on_dev(
    monkeypatch, field_test_client, field_chroma_collection, mock_jwks_server
):
    rows = _dev_questions("refuse", "deny")
    _assert_refusal_uniformity(monkeypatch, field_test_client, mock_jwks_server, rows)


def _assert_refusal_uniformity(monkeypatch, client, harness, rows: list[dict]) -> None:
    """The 10 refuse and deny rows give one payload by every refusal route.

    `client` must read the ingested seed-42 collection. test_heldout_gate.py
    runs the same check on the held-out rows.
    """
    settings = client.app.state.settings
    settings.chroma_collection = FIELD_COLLECTION
    assert len(rows) == 10
    forbidden = {
        Path(rel).name for row in rows for rel in row.get("forbidden_sources", [])
    }
    assert forbidden

    def ask_all() -> list[dict]:
        ask_router.limiter._storage.reset()
        bodies = []
        for row in rows:
            response = client.post(
                "/api/ask",
                json={"question": row["question"]},
                headers=_headers(harness, row["role"]),
            )
            bodies.append(_body(response))
        return bodies

    # 1. The model refuses after it saw the chunks it may read.
    settings.refusal_score_threshold = 0.0
    calls = _fake_ollama(monkeypatch, "The documents do not contain this information.")
    after_model = ask_all()
    assert len(calls) == 10 and all(c["think"] is False for c in calls)

    # 2. The top chunk is under the cutoff: no model call.
    settings.refusal_score_threshold = 1.1
    _no_ollama(monkeypatch)
    before_model = ask_all()

    # 3. The caller has no group at all.
    def denied(**_):
        raise PermissionError("no access groups: retrieval denied")

    monkeypatch.setattr("docmind.api.ask.retrieve_chunks", denied)
    no_group = ask_all()

    # Denied rows and out-of-corpus rows, by any route: one payload, every field.
    for bodies in (after_model, before_model, no_group):
        assert bodies == [FIXED_BODY] * 10
    assert not any(name in json.dumps(bodies) for name in forbidden)


def _superseded_names(collection) -> set[str]:
    metas = collection.get(where={"is_superseded": True}, include=["metadatas"])
    return {m["source_filename"] for m in metas["metadatas"]}


def test_default_query_excludes_superseded_chunks(
    monkeypatch, field_test_client, field_chroma_collection, mock_jwks_server
):
    client, harness = field_test_client, mock_jwks_server
    client.app.state.settings.chroma_collection = FIELD_COLLECTION
    client.app.state.settings.refusal_score_threshold = 0.0
    superseded = _superseded_names(field_chroma_collection)
    assert PET_V1 in superseded

    calls = _fake_ollama(monkeypatch, f"$450 [{PET_V2}, p.1]")
    for row in _dev_questions("answer"):
        if row["bucket"] != "stale_trap":
            continue
        headers = _headers(harness, row["role"])
        found = client.post(
            "/api/query",
            json={"question": row["question"], "top_k": 20},
            headers=headers,
        )
        names = {r["source_filename"] for r in found.json()["results"]}
        assert names and not names & superseded, row["id"]

        client.post("/api/ask", json={"question": row["question"]}, headers=headers)
        prompt = calls[-1]["messages"][1]["content"]
        assert "superseded_by" not in prompt and not any(
            n in prompt for n in superseded
        )


def test_explicit_version_query_retrieves_superseded_and_notes_supersession(
    monkeypatch, field_test_client, field_chroma_collection, mock_jwks_server
):
    for question in (
        "What did v1 say?",
        "What did version 2 say?",
        "What was in the previous version?",
        "Is there an older version of the policy?",
        "Show me the prior version.",
        "Which files are superseded?",
        "What was the late fee in 2024?",
    ):
        assert wants_historical_version(question), question
    for question in (
        "What is the pet fee?",
        "What is the rent in 2026?",
        "Is 2100 ok?",
    ):
        assert not wants_historical_version(question), question

    client, harness = field_test_client, mock_jwks_server
    client.app.state.settings.chroma_collection = FIELD_COLLECTION
    client.app.state.settings.refusal_score_threshold = 0.0
    headers = _headers(harness, "maintenance")  # the role of dev row q18
    question = "What did version 1 of the pet policy say about the cat deposit?"

    found = client.post(
        "/api/query", json={"question": question, "top_k": 20}, headers=headers
    )
    assert PET_V1 in {r["source_filename"] for r in found.json()["results"]}

    calls = _fake_ollama(
        monkeypatch, f"Version 1 is superseded by {PET_V2} [{PET_V1}, p.1]."
    )
    response = client.post(
        "/api/ask", json={"question": question, "top_k": 20}, headers=headers
    )
    assert response.status_code == 200 and not response.json()["refused"]
    system_prompt, user_prompt = (m["content"] for m in calls[-1]["messages"])
    assert f'superseded_by="{PET_V2}"' in user_prompt
    assert "superseded by that file" in system_prompt

    # Build the prompt by hand: only a superseded chunk gets the attribute.
    old = _chunk(source_filename=PET_V1, is_superseded=True, superseded_by=PET_V2)
    system_prompt, user_prompt = build_prompt("q?", [old, _chunk()], field_mode=True)
    assert user_prompt.count("superseded_by=") == 1
    assert "superseded_by" not in build_prompt("q?", [_chunk()], field_mode=True)[0]


def test_non_field_empty_chunks_message_preserved():
    result = generate_answer("test?", chunks=[])
    assert (
        result.answer == "No relevant documents found. Please upload a document first."
    )
    assert (result.model, result.chunks_used, result.refused) == ("none", 0, False)
    assert result.input_tokens is None and result.output_tokens is None
    system_prompt, _ = build_prompt("q?", [_chunk()])
    assert "I could not find the answer in the provided documents." in system_prompt
    assert UNIFORM_REFUSAL_TEXT not in system_prompt

    # In field mode the same call is the fixed refusal.
    assert dataclasses.asdict(generate_answer("test?", [], field_mode=True)) == FIXED


# --- the eval runner: sweep and field mode -----------------------------------


def _row(expect: str, top: float | None, refused: bool = False) -> dict:
    retrieved = [] if top is None else [{"score": top}]
    return {"expect": expect, "retrieved": retrieved, "refused": refused}


def test_sweep_points_and_selection_rules():
    assert len(run.SWEEP_GRID) == 19
    assert run.SWEEP_GRID[0] == 0.15 and run.SWEEP_GRID[-1] == 0.6
    assert run.SWEEP_GRID[1] == 0.175

    # 5 refuse rows score 0.10 to 0.50, 20 answerable rows: 18 score 0.55 to 0.89,
    # one scores 0.30 and one is refused by the model.
    rows = [_row("refuse", s) for s in (0.10, 0.20, 0.30, 0.40, 0.50)]
    rows += [_row("answer", 0.55 + 0.02 * n) for n in range(18)]
    rows += [_row("answer", 0.30), _row("answer", 0.90, refused=True)]
    points = run.sweep_points(rows)
    by_cutoff = {p["threshold"]: p for p in points}
    assert [p["threshold"] for p in points] == list(run.SWEEP_GRID)
    assert all(type(p["f1"]) is float for p in points)  # the file is JSON

    low = by_cutoff[0.15]  # only the 0.10 refuse row is under the cutoff
    assert (low["tp"], low["fn"], low["fp"]) == (1, 4, 1)  # fp: the model refusal
    assert low["refusal_recall"] == 0.2 and low["refusal_precision"] == 0.5
    assert low["false_refusal_rate"] == 0.05
    top = by_cutoff[0.6]  # fp: 3 scores under 0.6, the 0.30 row, the model refusal
    assert (top["tp"], top["fn"], top["fp"]) == (5, 0, 5)

    # Recall 0.8 needs a cutoff over 0.40, and then the 0.30 row and the model
    # refusal are 2 false refusals (rate 0.1). No cutoff meets both limits.
    selected, met = run.select_threshold(points)
    assert met is False
    best = max(run.f1_of(p["tp"], p["fp"], p["fn"]) for p in points)
    assert run.f1_of(**{k: by_cutoff[selected][k] for k in ("tp", "fp", "fn")}) == best

    # With a clean split a cutoff meets both constraints. Ties go to the lowest FP,
    # then the lowest cutoff.
    clean = [_row("refuse", s) for s in (0.10, 0.12, 0.14, 0.2, 0.3)]
    clean += [_row("answer", 0.7) for _ in range(20)]
    selected, met = run.select_threshold(run.sweep_points(clean))
    assert met is True and selected == 0.325  # all 5 refused, no false refusal
    clean[-1] = _row("refuse", None)  # nothing came back: refused at every cutoff
    assert run.select_threshold(run.sweep_points(clean)) == (0.325, True)


def _field_args(**changes) -> argparse.Namespace:
    values = {
        "split": "dev",
        "sweep_threshold": False,
        "collection": FIELD_COLLECTION,
        "chroma_host": "localhost",
        "chroma_port": 0,
        "chroma_persist_dir": None,
        "backend": "ollama",
        "input_price_per_mtok": None,
        "output_price_per_mtok": None,
    }
    return argparse.Namespace(**{**values, **changes})


def test_field_mode_runner_with_a_stand_in_model(monkeypatch, field_chroma_collection):
    questions = run.load_questions("dev")

    def reply(kwargs):
        user = kwargs["messages"][1]["content"]
        question = next(
            q for q in questions if f"Question: {q['question']}\n\n" in user
        )
        if question["expect"] != "answer":
            return "REFUSE: not in the documents"
        gold = question["gold_sources"][0]
        place = f"p.{gold['locator']}" if gold["locator"].isdigit() else gold["locator"]
        text = ", ".join(question["must_contain"])
        return f"{text} [{gold['source_filename']}, {place}]\nConfidence: 8/10"

    calls = _fake_ollama(monkeypatch, reply)
    monkeypatch.setattr(run, "count_existing_tests", lambda: 127)
    monkeypatch.setattr(run, "low_power_mode", lambda: False)
    before = {k: v for k, v in os.environ.items() if k.startswith("DOCMIND_")}
    try:
        # The sweep: 25 non-deny rows, one pass with the cutoff at 0.
        sweep = run.field(_field_args(sweep_threshold=True), questions)
        assert (sweep["split"], sweep["question_count"]) == ("dev", 25)
        assert set(sweep) == {
            "split",
            "question_count",
            "selected_threshold",
            "constraints_met",
            "points",
        }
        assert [p["threshold"] for p in sweep["points"]] == list(run.SWEEP_GRID)
        assert sweep["selected_threshold"] in run.SWEEP_GRID
        assert isinstance(sweep["constraints_met"], bool)
        # The stand-in refuses every refuse row, so recall is 1 at every cutoff.
        assert all(p["tp"] == 5 and p["fn"] == 0 for p in sweep["points"])
        assert len(calls) == 25  # cutoff 0.0: every question reached the model

        # A normal run: 30 rows, the Settings cutoff, the T4 report shape.
        calls.clear()
        report = run.field(_field_args(), questions)
        assert len(report["questions"]) == 30
        assert report["refusal_score_threshold"] == Settings().refusal_score_threshold
        assert (report["model"], report["existing_test_count"]) == ("qwen3:14b", 127)
        assert report["summary"]["permission_leaks"] == {"leaks": 0, "n": 5}
        assert report["summary"]["refusal_uniformity_pass"] is True
        assert report["summary"]["refusal_recall"]["hits"] == 5
        assert {"hit_at_5", "answer_accuracy", "stale_trap_correct"} <= set(
            report["summary"]
        )
        for row in report["questions"]:
            if row["expect"] != "answer":
                assert row["refused"] and row["uniform_payload"], row["id"]
                assert (row["model"], row["input_tokens"]) == ("none", None)
        with pytest.raises(run.RunAbortError, match="dev split only"):
            run.field(_field_args(split="heldout", sweep_threshold=True), [])
    finally:
        session_store._sessions = {}
    assert {k: v for k, v in os.environ.items() if k.startswith("DOCMIND_")} == before
    # The sweep flag needs field mode. This aborts before any file is written.
    bad = [
        "--mode",
        "run0",
        "--split",
        "dev",
        "--sweep-threshold",
        "--output",
        "x.json",
    ]
    assert run.main(bad) == 2
