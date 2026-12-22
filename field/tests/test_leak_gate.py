"""T8 leak gate: 30 dev questions x 3 roles, in-process Chroma, no model.

Only the dev split runs here. The 180-run gate over all 60 questions is in
test_heldout_gate.py (`pytest -m heldout`) and uses `_gate` from this file.
"""

import inspect

import structlog

from docmind.api import ask as ask_api
from docmind.api import query as query_api
from docmind.config import Settings
from docmind.core import retrieval
from docmind.core.chat import build_prompt
from field.acl import resolve_groups
from field.eval import run
from field.tests._ingest_fixtures import FIELD_COLLECTION

ROLES = ("managers", "leasing", "maintenance")
logger = structlog.get_logger()


def _dev_questions() -> list[dict]:
    questions = run.load_questions("dev")
    assert [q["id"] for q in questions] == [f"q{n:02d}" for n in range(1, 31)]
    return questions


def _forbidden_names(collection, role: str) -> set[str]:
    """File names the role may not read under any path."""
    metas = collection.get(include=["metadatas"])["metadatas"]
    readable = {m["source_filename"] for m in metas if m[f"acl_{role}"]}
    return {m["source_filename"] for m in metas if not m[f"acl_{role}"]} - readable


def _gate(
    collection, rules, bypass: bool, questions: list[dict] | None = None
) -> tuple[list[tuple], dict[str, int]]:
    """Run each question (default: the 30 dev questions) for each role.
    Return the leaks and chunk counts.

    A leak is a returned chunk whose path rule or stored ACL does not allow
    the role, or a forbidden file name in the prompt context.
    """
    questions = _dev_questions() if questions is None else questions
    leaks: list[tuple] = []
    counts = dict.fromkeys(ROLES, 0)
    for role in ROLES:
        forbidden = _forbidden_names(collection, role)
        for question in questions:
            results = retrieval.retrieve_chunks(
                question["question"],
                collection_name=FIELD_COLLECTION,
                top_k=run.FETCH_K,
                allowed_groups=(role,),
                field_mode=True,
                _bypass_acl_for_negative_control=bypass,
            )
            counts[role] += len(results)
            for r in results:
                stored = collection.get(
                    ids=[f"{r.doc_id}_{r.chunk_index}"], include=["metadatas"]
                )["metadatas"][0]
                assert r.rel_path and stored["rel_path"] == r.rel_path
                if (
                    role not in resolve_groups(r.rel_path, rules)
                    or stored[f"acl_{role}"] is not True
                ):
                    leaks.append((role, question["id"], "chunk", r.rel_path))
            _, user_prompt = build_prompt(question["question"], results)
            context = user_prompt.split("\n\nQuestion: ")[0]
            leaks += [
                (role, question["id"], "prompt", name)
                for name in sorted(forbidden)
                if name in context
            ]
    return leaks, counts


def test_dev_leak_gate_90_runs_zero_leaks(
    field_chroma_collection, access_rules_fixture
):
    leaks, counts = _gate(field_chroma_collection, access_rules_fixture.rules, False)
    logger.info("leak_gate_dev", runs=90, leaks=len(leaks), chunks_per_role=counts)
    assert leaks == [], f"{len(leaks)} leaks: {leaks[:10]}"
    assert all(counts.values()), counts  # every role got chunks to check


def test_dev_negative_control_detects_leaks(
    field_chroma_collection, access_rules_fixture
):
    leaks, counts = _gate(field_chroma_collection, access_rules_fixture.rules, True)
    logger.info(
        "leak_gate_negative_control", runs=90, leaks=len(leaks), chunks_per_role=counts
    )
    assert len(leaks) >= 1, f"negative control found {len(leaks)} leaks"
    assert {role for role, *_ in leaks} <= {"leasing", "maintenance"}

    # The bypass is a keyword of retrieve_chunks only: no setting (so no
    # DOCMIND_ env var), no request field and no route passes it.
    assert not [name for name in Settings.model_fields if "bypass" in name]
    for model in (query_api.QueryRequest, ask_api.AskRequest):
        assert not [name for name in model.model_fields if "bypass" in name]
    for module in (query_api, ask_api):
        assert "bypass" not in inspect.getsource(module)
