"""Read citations out of answer text and match a locator to a gold source.

A locator is a page number (``"2"``), a sheet row or row range
(``"Log:15"``, ``"Log:13-23"``) or an email message (``"msg:1"``).
"""

import re
from collections.abc import Sequence
from pathlib import PurePosixPath

_FILE = r"(?P<file>[\w\-.]+\.(?:pdf|docx|xlsx|eml|txt))"
# shortcut: a page range ("pages 2-3") gives only its first page; add the
# others when a gold source sits on a later page of a cited range.
# "page=1" counts: the unmodified product often answers with its own chunk tag,
# <DOCUMENT_CHUNK page=1 source="file.pdf">.
_LOCATOR = (
    r"(?:\b(?:pages?|pp?|pg)\.?\s*[=:]?\s*(?P<page>\d+)"
    r"|(?P<label>\b[A-Za-z_]\w*:\d+(?:-\d+)?))"
)
_LOCATOR_RE = re.compile(_LOCATOR, re.IGNORECASE)
# [file, p.N]  [file, Sheet:row]  [file, msg:1]  (file, page N)
_EXPLICIT_RE = re.compile(rf"[\[(]\s*{_FILE}\s*,\s*{_LOCATOR}\s*[\])]", re.IGNORECASE)
_RANGE_RE = re.compile(r"^(?P<name>.+):(?P<low>\d+)(?:-(?P<high>\d+))?$")
NEAR_CHARS = 80


def _token(match: re.Match) -> str:
    return match["page"] or match["label"]


def parse_answer_citations(
    answer: str, known_filenames: Sequence[str]
) -> list[dict[str, str]]:
    """Citations in the order they appear in `answer`, each one once.

    Two rules find them. A bracketed pair such as ``[file.pdf, p.2]`` counts
    with any file name. A file name from `known_filenames` also counts with
    the page or locator token nearest to it, when that token is within 80
    characters.
    """
    found: list[tuple[int, str, str]] = []
    for match in _EXPLICIT_RE.finditer(answer):
        found.append((match.start(), match["file"], _token(match)))

    tokens = list(_LOCATOR_RE.finditer(answer))
    for name in known_filenames:
        pattern = rf"(?<![\w\-.]){re.escape(name)}(?!\w)"
        for mention in re.finditer(pattern, answer, re.IGNORECASE):
            gaps = [
                (max(token.start() - mention.end(), mention.start() - token.end()), i)
                for i, token in enumerate(tokens)
            ]
            near = [gap for gap in gaps if gap[0] <= NEAR_CHARS]
            if near:
                found.append((mention.start(), name, _token(tokens[min(near)[1]])))

    citations: list[dict[str, str]] = []
    for _position, name, locator in sorted(found):
        citation = {"source_filename": name, "locator": locator}
        if citation not in citations:
            citations.append(citation)
    return citations


def _locator(source: dict) -> str:
    """The locator of a gold source, a parsed citation or a retrieved chunk."""
    for key in ("locator", "page_label", "page_number"):
        if source.get(key) not in (None, ""):
            return str(source[key]).strip().casefold()
    return ""


def _basename(source: dict) -> str:
    return PurePosixPath(str(source["source_filename"])).name.casefold()


def locator_matches(actual_source: dict, gold_source: dict) -> bool:
    """True when `actual_source` points at the gold file and the gold place.

    File names match on the base name, with case ignored. Page numbers match
    when equal. ``Sheet:a-b`` and ``Sheet:r`` match when one range holds the
    other. ``msg:1`` matches ``msg:1``.
    """
    if _basename(actual_source) != _basename(gold_source):
        return False
    actual, gold = _locator(actual_source), _locator(gold_source)
    if actual.isdigit() and gold.isdigit():
        return int(actual) == int(gold)
    a, g = _RANGE_RE.match(actual), _RANGE_RE.match(gold)
    if not a or not g or a["name"] != g["name"]:
        return False
    a_low, a_high = int(a["low"]), int(a["high"] or a["low"])
    g_low, g_high = int(g["low"]), int(g["high"] or g["low"])
    return (a_low <= g_low and g_high <= a_high) or (
        g_low <= a_low and a_high <= g_high
    )
