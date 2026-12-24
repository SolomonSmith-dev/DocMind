"""Cited pages are read from the answer text (ticket 47, ADR-0001)."""

import pytest

from docmind.core.cited_pages import cited_pages, extract_cited_pages


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Rent is due on the first (page 3).", [3]),
        ("Rent is due on the first (Page 3).", [3]),
        ("See p. 4.", [4]),
        ("See p.4.", [4]),
        ("See pg. 4.", [4]),
        ("It is in [lease.pdf, p.2].", [2]),
        ("See pages 2 and 3.", [2, 3]),
        ("See pages 2, 3 and 5.", [2, 3, 5]),
        ("See pages 2 & 3.", [2, 3]),
        ("See pp. 2, 7.", [2, 7]),
        ("See pages 4-6.", [4, 5, 6]),
        ("See pages 4–6.", [4, 5, 6]),
        ("See pages 4 to 6.", [4, 5, 6]),
        ("See pages 2-3 and 9.", [2, 3, 9]),
        ("See page 2 and page 5.", [2, 5]),
        ("See page 5, then page 2, then page 5.", [5, 2]),
        ("See page 3, 2025 policy.", [3]),
        ("<DOCUMENT_CHUNK page=7>", [7]),
        ("See pages 6-4.", [6]),
        ("See pages 2, 3, and 5.", [2, 3, 5]),
        ("See pages 2, 3, & 5.", [2, 3, 5]),
        ("See page 2 — 5 units are vacant.", [2]),
        ("See page 5 — 2 units are vacant.", [5]),
        ("See page 2 - 5 units are vacant.", [2]),
        ("See pages 4 – 6.", [4, 5, 6]),
        ("See page 0.", []),
        ("It is on every page.", []),
        ("The top 3 reasons are rent, pets and parking.", []),
        ("Step 2 comes after step 1.", []),
        ("The answer names no page at all.", []),
        ("", []),
    ],
)
def test_extract_cited_pages(answer, expected):
    assert extract_cited_pages(answer) == expected


def test_a_very_wide_range_gives_its_two_ends():
    assert extract_cited_pages("See pages 1-100000.") == [1, 100000]


SOURCES = [(2, "b.pdf"), (4, "a.pdf"), (2, "a.pdf"), (7, "c.pdf")]


def test_a_cited_page_takes_the_filename_of_the_highest_ranked_source():
    assert cited_pages("See pages 2 and 4.", SOURCES) == [(2, "b.pdf"), (4, "a.pdf")]


def test_a_cited_page_no_source_has_gets_an_empty_filename():
    assert cited_pages("See page 9.", SOURCES) == [(9, "")]


def test_an_answer_naming_no_page_gives_no_cited_pages():
    assert cited_pages("No page is named.", SOURCES) == []
