"""The eval runner: citations, the rank fingerprint and the Run 0 guards.

No test calls a language model or the network.
"""

import argparse
import copy
import hashlib
import json

import pytest

from field.eval import run
from field.eval.citations import locator_matches, parse_answer_citations


@pytest.fixture
def client(tmp_path):
    """Unmodified DocMind in process, logged in as the Run 0 user."""
    client = run.open_client(tmp_path / "uploads")
    run.reset_state(client)
    run.login(client)
    yield client
    run.reset_state(client)


def _stub_mode(calls: list, error: Exception | None = None):
    def mode(args, questions):
        calls.append((args.split, [question["id"] for question in questions]))
        if error:
            raise error
        return {"rank_fingerprint": "0" * 16, "existing_test_count": 1}

    return mode


def test_runner_aborts_on_fallback_model(client, tmp_path, monkeypatch):
    from docmind.api import ask as ask_api
    from docmind.core import chat
    from docmind.core.retrieval import RetrievalResult

    chunk = RetrievalResult(
        text="The monthly dog fee is $45.",
        page_number=2,
        score=0.9,
        doc_id="d1",
        source_filename="pet_policy.pdf",
        chunk_index=0,
    )
    monkeypatch.setattr(ask_api, "retrieve_chunks", lambda **_: [chunk])

    def no_ollama(**_):
        raise ConnectionError("no Ollama in tests")

    class Answers:
        def __init__(self, **_):
            pass

        def chat(self, **_):
            return {"message": {"content": "It is $45 (page 2).\nConfidence: 9/10"}}

    # The product's own fallback path: the model call fails, the chunks come back.
    monkeypatch.setattr(chat.ollama_lib, "Client", no_ollama)
    with pytest.raises(run.RunAbortError, match="fallback"):
        run.ask(client, "What is the dog fee?")

    monkeypatch.setattr(chat.ollama_lib, "Client", Answers)
    body, latency_ms = run.ask(client, "What is the dog fee?")
    assert body["answer"] == "It is $45 (page 2)."
    assert body["model"] != "fallback" and latency_ms >= 0

    # The abort becomes exit code 2 and no results file.
    monkeypatch.setitem(
        run.MODES, "run0", _stub_mode([], run.RunAbortError("fallback"))
    )
    output = tmp_path / "out.json"
    argv = ["--mode", "run0", "--split", "dev", "--output", str(output)]
    assert run.main(argv) == 2
    assert not output.exists()


def test_rank_fingerprint_deterministic():
    item = {
        "rank": 1,
        "source_filename": "a.pdf",
        "page_number": 2,
        "page_label": None,
        "score": 0.5,
    }
    report = {"questions": [{"id": "q01", "retrieved": [item]}]}
    expected = hashlib.sha256(b"q01 1:a.pdf:2:0.5").hexdigest()[:16]

    assert run.field_rank_fingerprint(report) == expected
    assert run.field_rank_fingerprint(copy.deepcopy(report)) == expected

    for key, value in (("page_number", 3), ("score", 0.5001), ("rank", 2)):
        changed = copy.deepcopy(report)
        changed["questions"][0]["retrieved"][0][key] = value
        assert run.field_rank_fingerprint(changed) != expected

    # A page label replaces the page number in the hash.
    labelled = copy.deepcopy(report)
    labelled["questions"][0]["retrieved"][0]["page_label"] = "Log:2-11"
    by_label = hashlib.sha256(b"q01 1:a.pdf:Log:2-11:0.5").hexdigest()[:16]
    assert run.field_rank_fingerprint(labelled) == by_label

    # Equal scores come back from Chroma in any order. The runner fixes it.
    tied = [{**item, "source_filename": name} for name in ("b.pdf", "a.pdf")]
    low = [{**item, "score": 0.4}] * run.TOP_K
    ranked = run._ranked([*tied, *low])
    assert ranked == run._ranked([*low, *reversed(tied)])
    assert [r["source_filename"] for r in ranked[:2]] == ["a.pdf", "b.pdf"]
    assert [r["rank"] for r in ranked] == list(range(1, run.TOP_K + 1))


def test_parse_answer_citations_numeric_and_locators():
    known = [
        "pet_policy_v2_2026-01-15.pdf",
        "work_order_log_2025_q4.xlsx",
        "landscaping_renewal_2026.eml",
        "smoking_policy.docx",
    ]
    answer = (
        "Dogs cost $45 a month [pet_policy_v2_2026-01-15.pdf, p.2]. "
        "WO-1188 is still open [work_order_log_2025_q4.xlsx, Log:15]. "
        "Mossgate asks for $3,150 [landscaping_renewal_2026.eml, msg:1]. "
        "A second violation costs $150 (smoking_policy.docx, page 1)."
    )
    assert parse_answer_citations(answer, known) == [
        {"source_filename": "pet_policy_v2_2026-01-15.pdf", "locator": "2"},
        {"source_filename": "work_order_log_2025_q4.xlsx", "locator": "Log:15"},
        {"source_filename": "landscaping_renewal_2026.eml", "locator": "msg:1"},
        {"source_filename": "smoking_policy.docx", "locator": "1"},
    ]

    # A known file name counts with the nearest page token within 80 characters.
    loose = "The fine is on Page 1 of Smoking_Policy.docx. Vaping comes on page 7."
    assert parse_answer_citations(loose, known) == [
        {"source_filename": "smoking_policy.docx", "locator": "1"}
    ]
    # Run 0 answers often end with the product's own chunk tag.
    tag = 'It is $150.\n<DOCUMENT_CHUNK page=1 source="smoking_policy.docx">'
    assert parse_answer_citations(tag, known) == [
        {"source_filename": "smoking_policy.docx", "locator": "1"}
    ]
    assert parse_answer_citations("$150.\n<DOCUMENT_CHUNK page=13>", known) == []
    far = "smoking_policy.docx sets the fine. " + "x" * 80 + " See page 1."
    assert parse_answer_citations(far, known) == []
    # A bracketed pair counts with any file name. A loose unknown name does not.
    assert parse_answer_citations("[made_up.pdf, p.7] and other.pdf page 3", known) == [
        {"source_filename": "made_up.pdf", "locator": "7"}
    ]
    assert parse_answer_citations("The answer is on page 2.", known) == []

    def match(actual, gold_locator, name="policies/pet_policy.pdf"):
        gold = {"source_filename": name, "locator": gold_locator}
        return locator_matches(actual, gold)

    chunk = {"source_filename": "Pet_Policy.PDF", "page_number": 2, "page_label": None}
    assert match(chunk, "2")
    assert not match(chunk, "3")
    assert not match(chunk, "2", name="pet_policy_v1.pdf")
    assert match({"source_filename": "pet_policy.pdf", "locator": "2"}, "2")

    rows = {
        "source_filename": "pet_policy.pdf",
        "page_number": 1,
        "page_label": "Log:13-23",
    }
    assert match(rows, "Log:15") and match(rows, "Log:13-23")
    assert not match(rows, "Log:24") and not match(rows, "Aging:15")
    assert not match(rows, "1")
    assert match(
        {"source_filename": "pet_policy.pdf", "locator": "Log:15"}, "Log:13-23"
    )

    assert match({"source_filename": "pet_policy.pdf", "locator": "msg:1"}, "msg:1")
    # An email taken as plain text has page 1, not msg:1.
    assert not match({"source_filename": "pet_policy.pdf", "page_number": 1}, "msg:1")


def test_run0_limiter_reset_allows_80_uploads(client, seed42_corpus_dir, monkeypatch):
    from docmind.api import upload as upload_api

    # No embedding: this test is about the limiter and the failure counts.
    monkeypatch.setattr(upload_api, "store_chunks", lambda **_: 0)
    manifest_path = seed42_corpus_dir.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # A 429 on any of the 80 uploads would raise RunAbortError here.
    ingest = run.upload_corpus(client, seed42_corpus_dir, manifest)

    files, failed = ingest["files_by_format"], ingest["failed_by_format"]
    assert sum(files.values()) == 80
    # Since T6 the upload route takes XLSX and EML. The Run 0 numbers in
    # results/run0.json are from the product before that (commit 40f21a6).
    assert failed == {"pdf_scan": files["pdf_scan"]} and files["pdf_scan"] == 10
    reasons = {(f["format"], f["reason_code"]) for f in ingest["failures"]}
    assert reasons == {("pdf_scan", "NO_TEXT_EXTRACTED")}
    assert len(ingest["format_drift"]) == files["eml"]

    # The limit is real: with no reset, the 11th upload in a minute is refused.
    run.reset_limiters()
    statuses = [
        client.post("/api/upload", files={"file": ("a.txt", b"some text")}).status_code
        for _ in range(11)
    ]
    assert statuses == [201] * 10 + [429]


def test_run0_refusal_detection_matches_unmodified_chat_strings():
    from docmind.core import chat

    in_prompt, no_documents = run.REFUSAL_STRINGS
    system_prompt, _user_prompt = chat.build_prompt("q", [])
    assert in_prompt in system_prompt.casefold()
    empty = chat.generate_answer("q", [])
    assert no_documents in empty.answer.casefold()

    def refused(answer: str, chunks_used: int = 5) -> bool:
        return run.run0_refused({"answer": answer, "chunks_used": chunks_used})

    assert refused(empty.answer, empty.chunks_used)
    assert refused("I could not find the answer in the provided documents.")
    assert refused("Sorry. I COULD NOT FIND THE ANSWER IN THE PROVIDED DOCUMENTS.")
    assert refused("  I could not find any hours for a fitness center.")
    assert refused("The dog fee is $45.", chunks_used=0)
    assert not refused("The dog fee is $45 (page 2).")


def test_anthropic_backend_needs_both_prices_and_reports_cost(
    tmp_path, monkeypatch, capsys, field_chroma_collection
):
    from docmind.core.session import session_store
    from field.tests._ingest_fixtures import FIELD_COLLECTION
    from field.tests.test_model_guard import _fake_anthropic
    from field.tests.test_refusal_and_versions import _no_ollama

    # A missing price stops the run before the mode starts: no model call.
    calls = []
    output = tmp_path / "anthropic.json"
    argv = ["--split", "dev", "--output", str(output), "--backend", "anthropic"]
    one_price = ["--input-price-per-mtok", "2"]
    both = [*one_price, "--output-price-per-mtok", "10"]
    with monkeypatch.context() as stubbed:
        stubbed.setitem(run.MODES, "field", _stub_mode(calls))
        stubbed.setitem(run.MODES, "run0", _stub_mode(calls))
        assert run.main([*argv, "--mode", "field"]) == 2
        assert "--output-price-per-mtok" in capsys.readouterr().err
        assert run.main([*argv, "--mode", "field", *one_price]) == 2
        assert run.main([*argv, "--mode", "run0", *both]) == 2
        assert calls == [] and not output.exists()
        assert run.main([*argv, "--mode", "field", *both]) == 0
        assert len(calls) == 1

    # A field run on the Anthropic backend with a fake module. The boot guard
    # passes on the ingested collection, so the backend was set before boot.
    _no_ollama(monkeypatch)
    clients, asked = _fake_anthropic(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(run, "count_existing_tests", lambda: 127)
    monkeypatch.setattr(run, "low_power_mode", lambda: False)
    args = argparse.Namespace(
        split="dev",
        sweep_threshold=False,
        collection=FIELD_COLLECTION,
        chroma_host="localhost",
        chroma_port=0,
        chroma_persist_dir=None,
        backend="anthropic",
        input_price_per_mtok=2.0,
        output_price_per_mtok=10.0,
    )
    try:
        report = run.field(args, run.load_questions("dev")[:6])
    finally:
        session_store._sessions = {}
    rows = report["questions"]
    assert len(rows) == 6 and len(asked) >= 1
    assert clients == [{"api_key": "test-key"}] * len(asked)
    assert (report["model_backend"], report["model"]) == (
        "anthropic",
        "claude-haiku-5-5",
    )
    assert report["pricing"] == {"input_usd_per_mtok": 2.0, "output_usd_per_mtok": 10.0}
    # The fake uses 120 input and 30 output tokens for each call.
    assert sum(row["input_tokens"] or 0 for row in rows) == 120 * len(asked)
    assert report["summary"]["cost_usd_per_question"] == round(
        len(asked) * (120 * 2.0 + 30 * 10.0) / 1e6 / 6, 6
    )
    # A local model costs nothing, whatever the token counts.
    assert run.summarize(rows)["cost_usd_per_question"] == 0.0


def test_runner_blocks_heldout_without_explicit_flag(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setitem(run.MODES, "run0", _stub_mode(calls))
    output = tmp_path / "heldout.json"
    argv = ["--mode", "run0", "--split", "heldout", "--output", str(output)]

    assert run.main(argv) == 2
    assert calls == [] and not output.exists()
    assert "--allow-heldout-once" in capsys.readouterr().err

    # With the flag the mode runs (a stub here: no held-out question is asked).
    assert run.main([*argv, "--allow-heldout-once"]) == 0
    assert calls == [("heldout", [f"q{n}" for n in range(31, 61)])]
    assert output.exists()
