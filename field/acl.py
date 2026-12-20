"""Folder access rules: which staff groups may read a file.

The rules file is ``field/access-rules.yaml``. A path that matches no rule
has no groups. The caller must fail that file (``UNMATCHED_ACL``).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AccessRules:
    valid_groups: tuple[str, ...]
    rules: tuple[tuple[str, tuple[str, ...]], ...]  # (pattern, groups), file order


def load_access_rules(path: Path) -> AccessRules:
    """Read and check the rules file. Raises ValueError when it is not safe."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("default_deny") is not True:
        raise ValueError(f"{path}: default_deny must be true")
    valid = tuple(data["valid_groups"])
    rules = []
    for rule in data["rules"]:
        groups = tuple(rule["groups"])
        if not groups or set(groups) - set(valid):
            raise ValueError(f"{path}: bad groups for pattern {rule['pattern']!r}")
        rules.append((rule["pattern"], groups))
    return AccessRules(valid_groups=valid, rules=tuple(rules))


def resolve_groups(rel_path: str, rules: AccessRules) -> tuple[str, ...]:
    """Groups of the rule with the longest non-wildcard prefix; last rule on a tie.

    Returns ``()`` when no rule matches.
    """
    best, groups = -1, ()
    for pattern, rule_groups in rules.rules:
        prefix = len(pattern.split("*")[0])
        if fnmatchcase(rel_path, pattern) and prefix >= best:
            best, groups = prefix, rule_groups
    return groups


def intersect_duplicate_groups(
    path_groups: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, ...], bool]:
    """Groups that every copy of one file allows, and whether the copies differ.

    `path_groups` holds (rel_path, groups) for files with equal content.
    """
    first = path_groups[0][1]
    common = tuple(
        group for group in first if all(group in groups for _, groups in path_groups)
    )
    conflict = any(set(groups) != set(first) for _, groups in path_groups)
    return common, conflict


def acl_metadata_dict(
    groups: Sequence[str], valid_groups: Sequence[str]
) -> dict[str, bool]:
    """One boolean per valid group, for Chroma: ``{"acl_managers": True, ...}``."""
    return {f"acl_{group}": group in groups for group in valid_groups}


def build_chroma_acl_where(
    allowed_groups: Sequence[str],
    include_superseded: bool = False,
    doc_id: str | None = None,
) -> dict:
    """The one Chroma `where` filter for a field-mode query.

    A chunk matches when any of the groups may read it (``$or``). Superseded
    chunks are left out unless `include_superseded`. Raises PermissionError
    when there are no groups: no groups means no access, never all access.
    """
    if not allowed_groups:
        raise PermissionError("no access groups: retrieval denied")
    acl = [{f"acl_{group}": {"$eq": True}} for group in dict.fromkeys(allowed_groups)]
    clauses = [acl[0] if len(acl) == 1 else {"$or": acl}]
    if not include_superseded:
        clauses.append({"is_superseded": {"$eq": False}})
    if doc_id:
        clauses.append({"doc_id": {"$eq": doc_id}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
