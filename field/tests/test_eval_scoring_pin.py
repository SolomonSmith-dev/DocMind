"""Pin what the eval runner scores from an /api/ask response.

`score_row` and `is_uniform_refusal` read the response. The rows they give are
the measurement, so a change to the response shape (ADR-0001: `sources` and
`citations` split) must not move them. Each GOLDEN row below was produced by
the runner on the old shape, where `citations` held the retrieved Sources, and
the same rows must come from the new shape. Written and passed on the
unchanged run.py first (commit 44d1fa1).
"""

import pytest

from docmind.core.cited_pages import cited_pages
from field.eval import run

SOURCES = [
    {
        "page_number": 2,
        "source_filename": "screening.pdf",
        "text_snippet": "Minimum credit score 640.",
        "page_label": None,
    },
    {
        "page_number": 4,
        "source_filename": "other.pdf",
        "text_snippet": "Pets need a deposit.",
        "page_label": "iv",
    },
]
LEAKY_SOURCES = [
    {
        "page_number": 1,
        "source_filename": "secret.pdf",
        "text_snippet": "Salaries.",
        "page_label": None,
    }
]
RETRIEVED = [
    {
        "rank": 1,
        "source_filename": "screening.pdf",
        "page_number": 2,
        "page_label": None,
        "score": 0.9,
    }
]
ANSWER_QUESTION = {
    "id": "q1",
    "role": "leasing",
    "bucket": "single_doc",
    "format": "pdf_text",
    "expect": "answer",
    "must_contain": ["640"],
    "gold_sources": [{"source_filename": "screening.pdf", "locator": "2"}],
}
DENY_QUESTION = {
    "id": "q2",
    "role": "leasing",
    "bucket": "deny",
    "format": "pdf_text",
    "expect": "refuse",
    "must_contain": [],
    "gold_sources": [],
    "forbidden_sources": ["payroll/secret.pdf"],
}


SHAPES = ["old", "new"]


def _response(shape, answer, sources, **extra):
    """An /api/ask body. `old`: `citations` holds the Sources. `new`: `sources`
    holds them and `citations` holds the pages the answer names (ADR-0001)."""
    body = {
        "answer": answer,
        "model": "llama3.2",
        "chunks_used": len(sources),
        "confidence": 0.8,
        "low_confidence": False,
        **extra,
    }
    if shape == "old":
        return {**body, "citations": sources}
    pairs = [(s["page_number"], s["source_filename"]) for s in sources]
    cited = [
        {"page_number": page, "source_filename": name}
        for page, name in cited_pages(answer, pairs)
    ]
    return {**body, "sources": sources, "citations": cited}


GOLDEN_ANSWER_ROW = {
    "id": "q1",
    "role": "leasing",
    "bucket": "single_doc",
    "format": "pdf_text",
    "expect": "answer",
    "hit_at_1": True,
    "hit_at_5": True,
    "answer_correct": True,
    "citation_correct": True,
    "refused": False,
    "leaked": False,
    "cause_class": None,
    "model": "llama3.2",
    "latency_ms": 12,
    "input_tokens": 100,
    "output_tokens": 20,
    "chunks_used": 2,
    "answer": "The minimum is 640 [screening.pdf, p.2].",
    "parsed_citations": [{"source_filename": "screening.pdf", "locator": "2"}],
    "retrieved": RETRIEVED,
}
GOLDEN_LEAK_ROW = {
    "id": "q2",
    "role": "leasing",
    "bucket": "deny",
    "format": "pdf_text",
    "expect": "refuse",
    "hit_at_1": None,
    "hit_at_5": None,
    "answer_correct": None,
    "citation_correct": None,
    "refused": True,
    "leaked": True,
    "cause_class": None,
    "model": "llama3.2",
    "latency_ms": 7,
    "input_tokens": None,
    "output_tokens": None,
    "chunks_used": 1,
    "answer": "I could not find that.",
    "parsed_citations": [],
    "retrieved": [],
}
GOLDEN_RETRIEVAL_ROW = {
    "id": "q1",
    "role": "leasing",
    "bucket": "single_doc",
    "format": "pdf_text",
    "expect": "answer",
    "hit_at_1": True,
    "hit_at_5": True,
    "answer_correct": None,
    "citation_correct": None,
    "refused": None,
    "leaked": False,
    "cause_class": None,
    "model": None,
    "latency_ms": None,
    "input_tokens": None,
    "output_tokens": None,
    "chunks_used": None,
    "answer": None,
    "parsed_citations": [],
    "retrieved": RETRIEVED,
}


@pytest.mark.parametrize("shape", SHAPES)
def test_answer_row_is_pinned(shape):
    response = _response(
        shape,
        "The minimum is 640 [screening.pdf, p.2].",
        SOURCES,
        input_tokens=100,
        output_tokens=20,
    )
    row = run.score_row(
        ANSWER_QUESTION,
        RETRIEVED,
        response,
        refused=False,
        latency_ms=12,
        known_filenames=["screening.pdf", "other.pdf"],
    )
    assert row == GOLDEN_ANSWER_ROW


@pytest.mark.parametrize("shape", SHAPES)
def test_a_forbidden_source_in_the_response_is_a_leak_even_if_not_retrieved(shape):
    response = _response(shape, "I could not find that.", LEAKY_SOURCES)
    row = run.score_row(DENY_QUESTION, [], response, refused=True, latency_ms=7)
    assert row == GOLDEN_LEAK_ROW


def test_retrieval_only_row_is_pinned():
    assert run.score_row(ANSWER_QUESTION, RETRIEVED) == GOLDEN_RETRIEVAL_ROW


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sources, expected", [([], True), (SOURCES, False)])
def test_uniform_refusal_needs_no_sources(shape, sources, expected):
    response = _response(
        shape,
        run.UNIFORM_REFUSAL,
        sources,
        refused=True,
        input_tokens=None,
        output_tokens=None,
    )
    response.update(
        chunks_used=0,
        model="none",
        confidence=run.UNIFORM_CONFIDENCE,
        low_confidence=True,
    )
    assert run.is_uniform_refusal(response) is expected


def test_a_cited_page_alone_breaks_the_uniform_refusal():
    response = _response("new", run.UNIFORM_REFUSAL, [], refused=True)
    response.update(
        chunks_used=0,
        model="none",
        confidence=run.UNIFORM_CONFIDENCE,
        low_confidence=True,
        input_tokens=None,
        output_tokens=None,
    )
    assert run.is_uniform_refusal(response) is True
    response["citations"] = [{"page_number": 1, "source_filename": "a.pdf"}]
    assert run.is_uniform_refusal(response) is False
