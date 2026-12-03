"""USPTO CPC helpers shared by raw role-to-inventor retrieval experiments."""

from __future__ import annotations

from typing import Iterable


def cpc_ancestor_node_id(level: str, code: str) -> str:
    """Return the stable synthetic node id used by USPTO role generation."""

    return f"cpc::{level}::{code}"


def cpc_child_to_parents(group_codes: Iterable[str]) -> dict[str, set[str]]:
    """Build the safe group→subclass→class→section CPC hierarchy.

    The role generator deliberately avoids inferring parent CPC *groups* from
    string prefixes.  Retrieval follows the same conservative rule and only
    creates the section, class, and subclass connectors whose codes are
    structurally determined by an assigned CPC group code.
    """

    child_to_parents: dict[str, set[str]] = {}
    for raw_code in group_codes:
        code = str(raw_code).strip()
        if len(code) < 4:
            continue
        subclass_id = cpc_ancestor_node_id("subclass", code[:4])
        class_id = cpc_ancestor_node_id("class", code[:3])
        section_id = cpc_ancestor_node_id("section", code[:1])
        child_to_parents.setdefault(code, set()).add(subclass_id)
        child_to_parents.setdefault(subclass_id, set()).add(class_id)
        child_to_parents.setdefault(class_id, set()).add(section_id)
    return child_to_parents
