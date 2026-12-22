"""Versioned file names: ``<family>_v<N>_<YYYY-MM-DD>.<ext>``.

In one folder, the file with the highest (version, date) of a family is
current. The others are superseded by it.
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

_VERSION_RE = re.compile(
    r"^(?P<family>.+)_v(?P<version>\d+)_(?P<date>\d{4}-\d{2}-\d{2})\.(?P<ext>\w+)$",
    re.IGNORECASE,
)


# A question that names an old version or a past year asks for superseded files.
_HISTORICAL_RE = re.compile(
    r"\b(v\d+|version\s+\d+|previous\s+version|old(er)?\s+version"
    r"|prior\s+version|superseded|202[0-5])\b",
    re.IGNORECASE,
)


def wants_historical_version(question: str) -> bool:
    """True when `question` asks for an old version (an explicit cue, not a guess)."""
    return bool(_HISTORICAL_RE.search(question))


@dataclass(frozen=True)
class VersionInfo:
    family: str
    version: int
    date: str  # YYYY-MM-DD, so string order is date order
    ext: str


@dataclass(frozen=True)
class SupersessionInfo:
    is_superseded: bool = False
    superseded_by: str = ""  # file name of the current version
    doc_family: str = ""  # "" for a file name with no version


def parse_version_filename(filename: str) -> VersionInfo | None:
    match = _VERSION_RE.match(filename)
    if not match:
        return None
    return VersionInfo(
        family=match["family"],
        version=int(match["version"]),
        date=match["date"],
        ext=match["ext"],
    )


def compute_supersession(rel_paths: Sequence[str]) -> dict[str, SupersessionInfo]:
    """Supersession for every path. A family lives in one folder."""
    result = {rel_path: SupersessionInfo() for rel_path in rel_paths}
    families: dict[tuple[str, str], list[tuple[int, str, str]]] = defaultdict(list)
    for rel_path in rel_paths:
        path = PurePosixPath(rel_path)
        info = parse_version_filename(path.name)
        if info:
            key = (str(path.parent), info.family.casefold())
            families[key].append((info.version, info.date, rel_path))
    for (_folder, family), members in families.items():
        current = PurePosixPath(max(members)[2]).name
        for _version, _date, rel_path in members:
            name = PurePosixPath(rel_path).name
            result[rel_path] = SupersessionInfo(
                is_superseded=name != current,
                superseded_by="" if name == current else current,
                doc_family=family,
            )
    return result
