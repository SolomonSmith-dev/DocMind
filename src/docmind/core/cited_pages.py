"""Cited pages: the pages an answer names in its own text (ADR-0001).

A Source is a chunk the search returned. A Cited page is a page the answer
says it used, so the two lists can differ. This module reads the answer text
only. It never calls the model and never reads the index.
"""

import re
from collections.abc import Sequence

# A hyphen takes no spaces and an em-dash is not a range, so "page 2 - 5 units"
# and "page 2 — 5 units are vacant" name page 2 only.
_DASH = r"-|\s*–\s*|\s+to\s+"
_RANGE = rf"\d+(?:(?:{_DASH})\d+)?"
_LIST = rf"{_RANGE}(?:\s*(?:,\s*(?:and|&)|,|&|and)\s*{_RANGE})*"
# "pages 2, 3 and 5" and "pp. 2-4" take a list. "page 2" and "p. 2" take one
# number or range, so "page 3, 2025 policy" does not name page 2025.
_PLURAL = rf"\b(?:pages|pp)\b\.?\s*[=:]?\s*(?P<many>{_LIST})"
_SINGLE = rf"\b(?:page|pg|p)\b\.?\s*[=:]?\s*(?P<one>{_RANGE})"
_PAGES_RE = re.compile(f"{_PLURAL}|{_SINGLE}", re.IGNORECASE)
_NUMBER_RE = re.compile(rf"(\d+)(?:(?:{_DASH})(\d+))?")
# shortcut: a range wider than this gives its two ends only; raise it if a
# real answer cites a long run of pages.
MAX_RANGE_PAGES = 50


def extract_cited_pages(answer: str) -> list[int]:
    """Page numbers named in `answer`, in order of first mention, each once.

    Reads "page N", "p. N", "pages N and M", "pages N, M and K" and
    "pages N-M" (a range gives every page in it). Page 0 is not a page.
    """
    pages: list[int] = []
    for match in _PAGES_RE.finditer(answer):
        for low, high in _NUMBER_RE.findall(match["many"] or match["one"]):
            start, end = int(low), int(high or low)
            end = max(start, end)  # "5-2" is not a range: it names page 5
            span = (
                range(start, end + 1) if end - start < MAX_RANGE_PAGES else (start, end)
            )
            pages.extend(page for page in span if page > 0 and page not in pages)
    return pages


def cited_pages(
    answer: str, sources: Sequence[tuple[int, str]]
) -> list[tuple[int, str]]:
    """Each Cited page with a file name.

    `sources` holds (page, filename) pairs, best rank first. A page takes the
    file name of the highest-ranked Source with that page, or "" when no
    Source has it.
    """
    first_file: dict[int, str] = {}
    for page, filename in sources:
        first_file.setdefault(page, filename)
    return [(page, first_file.get(page, "")) for page in extract_cited_pages(answer)]
