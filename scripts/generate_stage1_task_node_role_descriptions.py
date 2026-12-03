#!/usr/bin/env python3
"""Generate Stage-1 task-node role descriptions for DBLP and USPTO tasks.

This is the KDD-local version of the older role-description scripts. It reads
task JSONL files, treats filtered DBLP FoS or USPTO CPC entries as task nodes,
writes prompts, and optionally calls an LLM to produce one role description per
node. USPTO records retain CPC codes as stable direct-node IDs, use official CPC
titles, can expand through the CPC section/class/subclass hierarchy, and are
automatically split into bounded node batches for reliable generation.

Default behavior is dry-run prompt generation only. Add --generate to call the
configured backend.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence


DEFAULT_SAMPLE_JSONL = "outputs/stage1_pilot_samples/smoke_200.jsonl"
DEFAULT_OUT_DIR = "outputs/stage1_task_node_role_descriptions_smoke_200"

CPC_SECTION_TITLES = {
    "A": "Human necessities",
    "B": "Performing operations; transporting",
    "C": "Chemistry; metallurgy",
    "D": "Textiles; paper",
    "E": "Fixed constructions",
    "F": "Mechanical engineering; lighting; heating; weapons; blasting",
    "G": "Physics",
    "H": "Electricity",
    "Y": "General tagging of new technological developments",
}


def load_dotenv() -> None:
    for directory in [Path.cwd(), *Path.cwd().parents]:
        paths = [directory / name for name in (".env", ".env.openai", ".env.together")]
        existing = [path for path in paths if path.exists()]
        if not existing:
            continue
        for path in existing:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        return


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=DEFAULT_SAMPLE_JSONL)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 means all papers")
    parser.add_argument(
        "--max-nodes-per-paper",
        type=int,
        default=0,
        help="Maximum direct FoS/CPC nodes per task. Use 0 for no cap.",
    )
    parser.add_argument("--min-fos-weight", type=float, default=0.4)
    parser.add_argument(
        "--taxonomy-domain",
        choices=("auto", "dblp", "uspto"),
        default="auto",
        help=(
            "Taxonomy/data domain. auto detects USPTO from domain=uspto or "
            "cpc_groups; otherwise it preserves the DBLP FoS behavior."
        ),
    )
    parser.add_argument(
        "--cpc-title-tsv",
        default="data/raw/uspto_patentsview_2024/g_cpc_title.tsv",
        help="PatentsView CPC title lookup used for readable USPTO node names.",
    )
    parser.add_argument(
        "--nodes-per-request",
        type=int,
        default=0,
        help=(
            "Maximum nodes requested from the LLM in one call. 0 uses all "
            "nodes for DBLP and an automatic safe chunk size of 16 for USPTO."
        ),
    )
    parser.add_argument(
        "--node-scope",
        choices=("direct", "expanded"),
        default="direct",
        help=(
            "direct keeps only assigned FoS/CPC nodes; expanded adds a root and "
            "FoS or CPC connector ancestors."
        ),
    )
    parser.add_argument(
        "--expanded-node-policy",
        choices=("all_ancestors", "minimal_tree"),
        default="all_ancestors",
        help=(
            "Only used with --node-scope expanded. all_ancestors keeps every "
            "available FoS/CPC ancestor; minimal_tree adds only the connectors "
            "needed to link direct nodes into a compact tree."
        ),
    )
    parser.add_argument("--fos-map", default="../data/dblp/FieldsOfStudy.txt")
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument(
        "--ancestor-min-covered-direct",
        type=int,
        default=1,
        help=(
            "Only used with --node-scope expanded. Keep non-direct ancestor nodes "
            "that cover at least this many direct FoS/CPC descendants. Direct "
            "nodes and root are always kept."
        ),
    )
    parser.add_argument(
        "--include-root-role",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only used with --node-scope expanded. Include a root role generated by the LLM.",
    )
    parser.add_argument(
        "--expanded-prompt-variant",
        choices=(
            "v2_boundary",
            "retrieval_dense",
            "keyword_query",
            "balanced_recall",
            "top1_recall_diverse",
            "evidence_facets",
            "direct_style",
            "v3_retrieval",
            "grounded_balanced",
            "grounded_ancestor_owned",
        ),
        default="v2_boundary",
        help=(
            "Only used with --node-scope expanded. v2_boundary preserves the original expanded prompt; "
            "the other variants tune role text for expert-embedding retrieval."
        ),
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Call the LLM. Without this flag, only prompts are written.",
    )
    parser.add_argument("--backend", choices=("together", "openai", "template"), default="together")
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--reasoning-effort",
        choices=("default", "low", "medium", "high"),
        default="default",
        help=(
            "Together GPT-OSS reasoning effort. 'default' omits the API field; "
            "use 'low' for high-volume structured role generation."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--retry", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=1)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def reconstruct_abstract(indexed_abstract: object) -> str:
    if not isinstance(indexed_abstract, dict):
        return ""
    inverted = indexed_abstract.get("InvertedIndex")
    if not isinstance(inverted, dict):
        return ""
    try:
        length = int(indexed_abstract.get("IndexLength") or 0)
    except (TypeError, ValueError):
        length = 0
    positions: Dict[int, str] = {}
    for token, raw_indices in inverted.items():
        if not isinstance(raw_indices, list):
            continue
        for raw_idx in raw_indices:
            try:
                positions[int(raw_idx)] = str(token)
            except (TypeError, ValueError):
                continue
    if length <= 0:
        length = max(positions, default=-1) + 1
    return " ".join(positions.get(idx, "") for idx in range(length)).strip()


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "node"


def canonical_name(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def load_fos_maps(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    name_to_id: dict[str, str] = {}
    id_to_name: dict[str, str] = {}
    id_to_level: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            fos_id = parts[0].strip()
            try:
                level = int(parts[1])
            except (TypeError, ValueError):
                level = -1
            norm_name = parts[2].strip()
            display_name = parts[3].strip()
            if not fos_id:
                continue
            label = display_name or norm_name or fos_id
            id_to_name[fos_id] = label
            id_to_level[fos_id] = level
            if norm_name:
                name_to_id[canonical_name(norm_name)] = fos_id
            if display_name:
                name_to_id[canonical_name(display_name)] = fos_id
    return name_to_id, id_to_name, id_to_level


ENTITY_RE = re.compile(r"/entity/(\d+)>")


def load_child_to_parents(path: Path) -> dict[str, set[str]]:
    child_to_parents: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            ids = ENTITY_RE.findall(line)
            if len(ids) < 2:
                continue
            child, parent = ids[0], ids[1]
            if child != parent:
                child_to_parents.setdefault(child, set()).add(parent)
    return child_to_parents


def ancestor_distances(node_id: str, child_to_parents: Mapping[str, set[str]]) -> dict[str, int]:
    distances: dict[str, int] = {}
    frontier = {node_id}
    seen = {node_id}
    depth = 0
    while frontier:
        depth += 1
        next_frontier: set[str] = set()
        for child in frontier:
            for parent in child_to_parents.get(child, set()):
                if parent in seen:
                    continue
                seen.add(parent)
                distances[parent] = depth
                next_frontier.add(parent)
        frontier = next_frontier
    return distances


def shortest_parent_paths(node_id: str, child_to_parents: Mapping[str, set[str]]) -> dict[str, list[str]]:
    paths: dict[str, list[str]] = {node_id: [node_id]}
    frontier = [node_id]
    for child in frontier:
        for parent in sorted(child_to_parents.get(child, set())):
            if parent in paths:
                continue
            paths[parent] = [*paths[child], parent]
            frontier.append(parent)
    return paths


def minimal_connector_paths(
    direct_fos_ids: Sequence[str],
    child_to_parents: Mapping[str, set[str]],
) -> dict[str, list[str]]:
    numeric_ids = [node_id for node_id in direct_fos_ids if not node_id.startswith("slug::")]
    if not numeric_ids:
        return {}
    path_maps = {node_id: shortest_parent_paths(node_id, child_to_parents) for node_id in numeric_ids}

    direct_sets = {node_id: set(paths) for node_id, paths in path_maps.items()}
    neighbors: dict[str, set[str]] = {node_id: set() for node_id in numeric_ids}
    for idx, left in enumerate(numeric_ids):
        for right in numeric_ids[idx + 1 :]:
            if direct_sets[left] & direct_sets[right]:
                neighbors[left].add(right)
                neighbors[right].add(left)

    components: list[list[str]] = []
    seen: set[str] = set()
    for node_id in numeric_ids:
        if node_id in seen:
            continue
        stack = [node_id]
        seen.add(node_id)
        component: list[str] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in sorted(neighbors[current]):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        components.append(sorted(component))

    selected: dict[str, list[str]] = {}

    def candidate_key(candidate: str, component: Sequence[str]) -> tuple[int, int, str]:
        selected_paths = [path_maps[node_id][candidate] for node_id in component]
        union_nodes = {path_node for path in selected_paths for path_node in path}
        total_hops = sum(len(path) - 1 for path in selected_paths)
        return (len(union_nodes), total_hops, candidate)

    for component in components:
        if len(component) == 1:
            selected[component[0]] = [component[0]]
            continue
        common_ancestors: set[str] | None = None
        for node_id in component:
            nodes = direct_sets[node_id]
            common_ancestors = nodes if common_ancestors is None else common_ancestors & nodes
        if common_ancestors:
            best_connector = min(common_ancestors, key=lambda candidate: candidate_key(candidate, component))
            for node_id in component:
                selected[node_id] = path_maps[node_id][best_connector]
            continue

        coverage: dict[str, set[str]] = {}
        component_set = set(component)
        for node_id in component:
            for candidate in path_maps[node_id]:
                covered = coverage.setdefault(candidate, set())
                covered.add(node_id)
        shared_candidates = {
            candidate
            for candidate, covered in coverage.items()
            if len(covered & component_set) >= 2
        }
        for node_id in component:
            local_candidates = shared_candidates & set(path_maps[node_id])
            if not local_candidates:
                selected[node_id] = [node_id]
                continue
            best_connector = min(
                local_candidates,
                key=lambda candidate: (
                    len(path_maps[node_id][candidate]) - 1,
                    -len(coverage[candidate] & component_set),
                    candidate,
                ),
            )
            selected[node_id] = path_maps[node_id][best_connector]

    return selected


def extract_nodes(
    obj: dict,
    max_nodes: int,
    min_weight: float,
) -> List[dict]:
    fos_items = obj.get("fos") or []
    candidates: List[dict] = []
    seen_names: set[str] = set()
    for item in fos_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        try:
            weight = float(item.get("w", item.get("weight", 0.0)) or 0.0)
        except (TypeError, ValueError):
            weight = 0.0
        if weight < min_weight:
            continue
        candidates.append(
            {
                "node_id": f"fos::{slugify(name)}",
                "node_name": name,
                "node_level": "fos",
                "node_weight": weight,
            }
        )
    candidates.sort(key=lambda row: (-row["node_weight"], row["node_name"].lower()))
    if max_nodes > 0:
        return candidates[:max_nodes]
    return candidates


def detect_taxonomy_domain(obj: Mapping[str, object], requested: str) -> str:
    if requested != "auto":
        return requested
    if str(obj.get("domain") or "").strip().lower() == "uspto":
        return "uspto"
    if obj.get("cpc_groups"):
        return "uspto"
    return "dblp"


def load_cpc_taxonomy_labels(
    path: Path,
    wanted_codes: set[str],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """Load readable labels for requested CPC groups and their safe ancestors."""

    if not wanted_codes:
        return {}, {}, {}, {}
    wanted_subclasses = {code[:4] for code in wanted_codes}
    wanted_classes = {code[:3] for code in wanted_codes}
    wanted_sections = {code[:1] for code in wanted_codes}
    group_titles: dict[str, str] = {}
    subclass_titles: dict[str, str] = {}
    class_titles: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {
            "cpc_group",
            "cpc_group_title",
            "cpc_subclass",
            "cpc_subclass_title",
            "cpc_class",
            "cpc_class_title",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing CPC title fields: {sorted(missing)}")
        for row in reader:
            group = str(row.get("cpc_group") or "").strip()
            if group in wanted_codes:
                title = " ".join(str(row.get("cpc_group_title") or "").split())
                if title:
                    group_titles[group] = title
            subclass = str(row.get("cpc_subclass") or "").strip()
            if subclass in wanted_subclasses and subclass not in subclass_titles:
                title = " ".join(str(row.get("cpc_subclass_title") or "").split())
                if title:
                    subclass_titles[subclass] = title
            class_id = str(row.get("cpc_class") or "").strip()
            if class_id in wanted_classes and class_id not in class_titles:
                title = " ".join(str(row.get("cpc_class_title") or "").split())
                if title:
                    class_titles[class_id] = title

    base_labels: dict[str, str] = {}
    for code in wanted_codes:
        exact = group_titles.get(code)
        if exact:
            base_labels[code] = exact
            continue
        fallback = subclass_titles.get(code[:4]) or class_titles.get(code[:3])
        if fallback:
            base_labels[code] = f"{fallback} [{code}; group title unavailable]"
        else:
            base_labels[code] = f"CPC classification [{code}; title unavailable]"

    codes_by_label: dict[str, list[str]] = {}
    for code, label in base_labels.items():
        codes_by_label.setdefault(label, []).append(code)
    labels: dict[str, str] = {}
    for label, codes in codes_by_label.items():
        for code in codes:
            labels[code] = f"{label} [{code}]" if len(codes) > 1 else label
    section_titles = {
        section: CPC_SECTION_TITLES.get(section, f"CPC section {section}")
        for section in wanted_sections
    }
    return labels, subclass_titles, class_titles, section_titles


def load_cpc_labels(path: Path, wanted_codes: set[str]) -> dict[str, str]:
    """Backward-compatible direct CPC group label loader."""

    labels, _, _, _ = load_cpc_taxonomy_labels(path, wanted_codes)
    return labels


def uspto_cpc_codes(obj: Mapping[str, object]) -> set[str]:
    codes: set[str] = set()
    for item in obj.get("cpc_groups") or []:
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("group") or item.get("code") or item.get("id") or "").strip()
        if code:
            codes.add(code)
    if codes:
        return codes
    for item in obj.get("fos") or []:
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("id") or item.get("code") or item.get("group") or "").strip()
        if code:
            codes.add(code)
    return codes


def extract_uspto_nodes(
    obj: Mapping[str, object],
    max_nodes: int,
    min_weight: float,
    cpc_labels: Mapping[str, str],
) -> List[dict]:
    """Extract stable CPC-code task nodes from a native USPTO task record."""

    fos_weights: dict[str, float] = {}
    for item in obj.get("fos") or []:
        if not isinstance(item, Mapping):
            continue
        code = str(
            item.get("id")
            or item.get("code")
            or item.get("group")
            or item.get("name")
            or ""
        ).strip()
        try:
            weight = float(item.get("w", item.get("weight", 1.0)) or 0.0)
        except (TypeError, ValueError):
            weight = 0.0
        if code:
            fos_weights[code] = weight

    candidates: List[dict] = []
    seen_codes: set[str] = set()
    for item in obj.get("cpc_groups") or []:
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("group") or item.get("code") or item.get("id") or "").strip()
        if not code or code in seen_codes:
            continue
        weight = fos_weights.get(code, 1.0)
        if weight < min_weight:
            continue
        seen_codes.add(code)
        candidates.append(
            {
                "node_id": code,
                "node_name": cpc_labels.get(code, f"CPC classification [{code}]"),
                "node_level": "cpc_group",
                "node_weight": weight,
                "cpc_type": str(item.get("type") or "").strip(),
                "cpc_section": str(item.get("section") or code[:1]).strip(),
                "cpc_class": str(item.get("class") or code[:3]).strip(),
                "cpc_subclass": str(item.get("subclass") or code[:4]).strip(),
            }
        )

    if not candidates:
        for code in sorted(uspto_cpc_codes(obj)):
            weight = fos_weights.get(code, 1.0)
            if weight < min_weight:
                continue
            candidates.append(
                {
                    "node_id": code,
                    "node_name": cpc_labels.get(code, f"CPC classification [{code}]"),
                    "node_level": "cpc_group",
                    "node_weight": weight,
                    "cpc_type": "",
                    "cpc_section": code[:1],
                    "cpc_class": code[:3],
                    "cpc_subclass": code[:4],
                }
            )

    candidates.sort(key=lambda row: (-float(row["node_weight"]), str(row["node_id"])))
    if max_nodes > 0:
        return candidates[:max_nodes]
    return candidates


def cpc_ancestor_node_id(level: str, code: str) -> str:
    return f"cpc::{level}::{code}"


def extract_expanded_uspto_nodes(
    obj: Mapping[str, object],
    max_nodes: int,
    min_weight: float,
    cpc_labels: Mapping[str, str],
    cpc_subclass_labels: Mapping[str, str],
    cpc_class_labels: Mapping[str, str],
    cpc_section_labels: Mapping[str, str],
    include_root_role: bool,
    ancestor_min_covered_direct: int,
    expanded_node_policy: str,
) -> List[dict]:
    """Expand assigned CPC groups through safe section/class/subclass ancestors."""

    direct_nodes = extract_uspto_nodes(
        obj,
        max_nodes=max_nodes,
        min_weight=min_weight,
        cpc_labels=cpc_labels,
    )
    expanded: dict[str, dict] = {}
    if include_root_role:
        expanded["__root__"] = {
            "node_id": "__root__",
            "node_name": "Whole patent",
            "node_level": "root",
            "node_weight": 1.0,
            "is_root": True,
            "is_direct": False,
            "ancestor_depth": 0,
            "tree_parent_node_ids": [],
            "direct_descendant_node_ids": [],
            "direct_descendant_node_names": [],
            "cpc_type": "",
            "cpc_section": "",
            "cpc_class": "",
            "cpc_subclass": "",
        }

    full_rows: dict[str, dict] = {}
    child_to_parents: dict[str, set[str]] = {}
    for direct in direct_nodes:
        direct_id = str(direct["node_id"])
        section = str(direct.get("cpc_section") or direct_id[:1])
        class_id = str(direct.get("cpc_class") or direct_id[:3])
        subclass = str(direct.get("cpc_subclass") or direct_id[:4])
        subclass_node_id = cpc_ancestor_node_id("subclass", subclass)
        class_node_id = cpc_ancestor_node_id("class", class_id)
        section_node_id = cpc_ancestor_node_id("section", section)

        full_rows[direct_id] = {
            **direct,
            "is_root": False,
            "is_direct": True,
            "ancestor_depth": 0,
            "tree_parent_node_ids": [],
            "direct_descendant_node_ids": [direct_id],
            "direct_descendant_node_names": [str(direct["node_name"])],
        }
        full_rows.setdefault(
            subclass_node_id,
            {
                "node_id": subclass_node_id,
                "node_name": cpc_subclass_labels.get(
                    subclass,
                    f"CPC subclass {subclass}",
                ),
                "node_level": "cpc_subclass",
                "node_weight": 0.0,
                "is_root": False,
                "is_direct": False,
                "ancestor_depth": 1,
                "tree_parent_node_ids": [],
                "direct_descendant_node_ids": [],
                "direct_descendant_node_names": [],
                "cpc_type": "",
                "cpc_section": section,
                "cpc_class": class_id,
                "cpc_subclass": subclass,
            },
        )
        full_rows.setdefault(
            class_node_id,
            {
                "node_id": class_node_id,
                "node_name": cpc_class_labels.get(class_id, f"CPC class {class_id}"),
                "node_level": "cpc_class",
                "node_weight": 0.0,
                "is_root": False,
                "is_direct": False,
                "ancestor_depth": 2,
                "tree_parent_node_ids": [],
                "direct_descendant_node_ids": [],
                "direct_descendant_node_names": [],
                "cpc_type": "",
                "cpc_section": section,
                "cpc_class": class_id,
                "cpc_subclass": "",
            },
        )
        full_rows.setdefault(
            section_node_id,
            {
                "node_id": section_node_id,
                "node_name": cpc_section_labels.get(section, f"CPC section {section}"),
                "node_level": "cpc_section",
                "node_weight": 0.0,
                "is_root": False,
                "is_direct": False,
                "ancestor_depth": 3,
                "tree_parent_node_ids": [],
                "direct_descendant_node_ids": [],
                "direct_descendant_node_names": [],
                "cpc_type": "",
                "cpc_section": section,
                "cpc_class": "",
                "cpc_subclass": "",
            },
        )
        child_to_parents[direct_id] = {subclass_node_id}
        child_to_parents[subclass_node_id] = {class_node_id}
        child_to_parents[class_node_id] = {section_node_id}

    def add_direct_coverage(row: dict, direct: Mapping[str, object]) -> None:
        direct_id = str(direct["node_id"])
        direct_name = str(direct["node_name"])
        row["node_weight"] = max(
            float(row.get("node_weight") or 0.0),
            float(direct.get("node_weight") or 0.0),
        )
        if direct_id not in row["direct_descendant_node_ids"]:
            row["direct_descendant_node_ids"].append(direct_id)
            row["direct_descendant_node_names"].append(direct_name)

    if expanded_node_policy == "minimal_tree":
        selected_paths = minimal_connector_paths(
            [str(node["node_id"]) for node in direct_nodes],
            child_to_parents,
        )
        for direct in direct_nodes:
            direct_id = str(direct["node_id"])
            path = selected_paths.get(direct_id, [direct_id])
            for index, node_id in enumerate(path):
                row = expanded.setdefault(node_id, dict(full_rows[node_id]))
                if not row.get("is_direct"):
                    add_direct_coverage(row, direct)
                if index + 1 < len(path):
                    row["tree_parent_node_ids"] = [path[index + 1]]
        if include_root_role:
            for row in expanded.values():
                if row.get("is_root") or row.get("tree_parent_node_ids"):
                    continue
                row["tree_parent_node_ids"] = ["__root__"]
    else:
        expanded.update(
            {
                str(direct["node_id"]): dict(full_rows[str(direct["node_id"])])
                for direct in direct_nodes
            }
        )
        for direct in direct_nodes:
            direct_id = str(direct["node_id"])
            path = [direct_id]
            current = direct_id
            while child_to_parents.get(current):
                current = next(iter(child_to_parents[current]))
                path.append(current)
            for index, node_id in enumerate(path):
                row = expanded.setdefault(node_id, dict(full_rows[node_id]))
                if not row.get("is_direct"):
                    add_direct_coverage(row, direct)
                if index + 1 < len(path):
                    row["tree_parent_node_ids"] = [path[index + 1]]
        if include_root_role:
            for row in expanded.values():
                if row.get("is_root") or row.get("tree_parent_node_ids"):
                    continue
                row["tree_parent_node_ids"] = ["__root__"]

    rows = [
        row
        for row in expanded.values()
        if row.get("is_root")
        or row.get("is_direct")
        or len(row.get("direct_descendant_node_ids") or [])
        >= ancestor_min_covered_direct
    ]
    kept_ids = {str(row["node_id"]) for row in rows}
    for row in rows:
        parents = [
            str(parent_id)
            for parent_id in row.get("tree_parent_node_ids") or []
            if str(parent_id) in kept_ids
        ]
        if (
            include_root_role
            and not row.get("is_root")
            and not parents
            and "__root__" in kept_ids
        ):
            parents = ["__root__"]
        row["tree_parent_node_ids"] = parents
    rows.sort(
        key=lambda row: (
            0 if row.get("is_root") else 1,
            int(row.get("ancestor_depth") or 0),
            0 if row.get("is_direct") else 1,
            str(row.get("node_name") or "").lower(),
            str(row.get("node_id") or ""),
        )
    )
    return rows


def extract_expanded_nodes(
    obj: dict,
    max_nodes: int,
    min_weight: float,
    name_to_fos_id: Mapping[str, str],
    id_to_name: Mapping[str, str],
    id_to_level: Mapping[str, int],
    child_to_parents: Mapping[str, set[str]],
    include_root_role: bool,
    ancestor_min_covered_direct: int,
    expanded_node_policy: str,
) -> List[dict]:
    direct_nodes = extract_nodes(obj, max_nodes=max_nodes, min_weight=min_weight)
    expanded: dict[str, dict] = {}
    if include_root_role:
        expanded["__root__"] = {
            "node_id": "__root__",
            "node_name": "Whole paper",
            "node_level": "root",
            "node_weight": 1.0,
            "is_root": True,
            "is_direct": False,
            "ancestor_depth": 0,
            "tree_parent_node_ids": [],
            "direct_descendant_node_ids": [],
            "direct_descendant_node_names": [],
        }

    direct_fos_ids: list[str] = []
    direct_by_id: dict[str, dict] = {}
    for node in direct_nodes:
        fos_id = name_to_fos_id.get(canonical_name(str(node["node_name"])))
        if not fos_id:
            fos_id = f"slug::{node['node_id']}"
        direct_fos_ids.append(fos_id)
        direct_by_id[fos_id] = node
        expanded[fos_id] = {
            "node_id": fos_id,
            "node_name": id_to_name.get(fos_id, node["node_name"]),
            "node_level": id_to_level.get(fos_id, "fos"),
            "node_weight": node["node_weight"],
            "is_root": False,
            "is_direct": True,
            "ancestor_depth": 0,
            "tree_parent_node_ids": [],
            "direct_descendant_node_ids": [fos_id],
            "direct_descendant_node_names": [str(node["node_name"])],
        }

    if expanded_node_policy == "minimal_tree":
        selected_paths = minimal_connector_paths(direct_fos_ids, child_to_parents)
        for direct_fos_id, path in selected_paths.items():
            direct_node = direct_by_id[direct_fos_id]
            for depth, node_id in enumerate(path):
                row = expanded.setdefault(
                    node_id,
                    {
                        "node_id": node_id,
                        "node_name": id_to_name.get(node_id, node_id),
                        "node_level": id_to_level.get(node_id, "fos"),
                        "node_weight": 0.0,
                        "is_root": False,
                        "is_direct": False,
                        "ancestor_depth": depth,
                        "tree_parent_node_ids": [],
                        "direct_descendant_node_ids": [],
                        "direct_descendant_node_names": [],
                    },
                )
                row["node_weight"] = max(float(row.get("node_weight") or 0.0), float(direct_node["node_weight"]))
                current_depth = row.get("ancestor_depth")
                row["ancestor_depth"] = min(int(current_depth), depth) if current_depth is not None else depth
                if depth + 1 < len(path) and path[depth + 1] not in row["tree_parent_node_ids"]:
                    row["tree_parent_node_ids"].append(path[depth + 1])
                if direct_fos_id not in row["direct_descendant_node_ids"]:
                    row["direct_descendant_node_ids"].append(direct_fos_id)
                    row["direct_descendant_node_names"].append(str(direct_node["node_name"]))
        if include_root_role:
            for row in expanded.values():
                if row.get("is_root") or row.get("tree_parent_node_ids"):
                    continue
                row["tree_parent_node_ids"] = ["__root__"]
    else:
        for direct_fos_id in direct_fos_ids:
            if direct_fos_id.startswith("slug::"):
                continue
            direct_node = direct_by_id[direct_fos_id]
            for ancestor_id, depth in ancestor_distances(direct_fos_id, child_to_parents).items():
                row = expanded.setdefault(
                    ancestor_id,
                    {
                        "node_id": ancestor_id,
                        "node_name": id_to_name.get(ancestor_id, ancestor_id),
                        "node_level": id_to_level.get(ancestor_id, "fos"),
                        "node_weight": 0.0,
                        "is_root": False,
                        "is_direct": False,
                        "ancestor_depth": depth,
                        "tree_parent_node_ids": [],
                        "direct_descendant_node_ids": [],
                        "direct_descendant_node_names": [],
                    },
                )
                row["node_weight"] = max(float(row.get("node_weight") or 0.0), float(direct_node["node_weight"]))
                current_depth = row.get("ancestor_depth")
                row["ancestor_depth"] = min(int(current_depth), depth) if current_depth is not None else depth
                if direct_fos_id not in row["direct_descendant_node_ids"]:
                    row["direct_descendant_node_ids"].append(direct_fos_id)
                    row["direct_descendant_node_names"].append(str(direct_node["node_name"]))

    rows = [
        row
        for row in expanded.values()
        if row.get("is_root")
        or row.get("is_direct")
        or len(row.get("direct_descendant_node_ids") or []) >= ancestor_min_covered_direct
    ]
    rows.sort(
        key=lambda row: (
            0 if row.get("is_root") else 1,
            int(row.get("ancestor_depth") or 0),
            0 if row.get("is_direct") else 1,
            str(row.get("node_name") or "").lower(),
        )
    )
    return rows


def title_abstract(obj: dict) -> str:
    title = str(obj.get("title", "")).strip()
    abstract = str((obj.get("stage1_sample") or {}).get("abstract") or "").strip()
    if not abstract:
        abstract = str(obj.get("abstract") or "").strip()
    if not abstract:
        abstract = reconstruct_abstract(obj.get("indexed_abstract"))
    if title and abstract:
        return f"Title: {title}\nAbstract: {abstract}"
    return title or abstract


def system_prompt() -> str:
    return (
        "You generate JSON node-specific technical expertise profiles for "
        "research and patent team formation. Return only valid JSON."
    )


def build_prompt(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    node_lines = "\n".join(
        f"{node['node_id']} | {node['node_name']} | {node['node_level']}"
        for node in nodes
    )
    return f"""You are analyzing a research paper as a team-formation task.

You are given a paper (title + abstract) and a LIST of taxonomy nodes
for this paper. For EACH node, write a short node-specific research-
expertise paragraph describing the SINGLE technical facet of this paper
that this node is responsible for. The paragraphs will be embedded and
compared against experts' historical paper embeddings -- write in a
paper-like research-expertise style, and make the paragraphs
DISCRIMINATE between nodes.

Paper id: {paper_id}
Title/abstract:
{text}

Taxonomy nodes (id | name | level):
{node_lines}

REQUIREMENTS:
1. ONE FACET PER NODE. Each paragraph covers only the part of the paper
   tied to this node. Never restate the whole paper in every node.
2. NODES MUST DIFFER. No two paragraphs should be near-identical. Use the
   fact that you see all nodes at once to push each toward a distinct facet.
3. A broad/high-level node must NOT absorb the content of its more specific
   siblings. If a node is broad, describe the paper's facet at the level of
   generality that node actually owns -- do not pull in sibling specifics.
4. evidence_from_abstract: 1-3 short spans. Prefer non-overlapping sentences
   or clauses across nodes. If a sentence genuinely contains two concepts,
   two nodes may share it but must highlight different clauses/aspects.
5. Avoid phrases like "This task requires an expert who can".

OUTPUT -- JSON array, one object per node:
{{ paper_id, node_id, role_description, key_capabilities, evidence_from_abstract }}

Return the JSON array in exactly the same node order as the input list."""


def shortened_prompt_label(value: object, max_chars: int = 700) -> str:
    label = " ".join(str(value or "").split())
    if len(label) <= max_chars:
        return label
    return label[: max_chars - 1].rstrip() + "…"


def related_uspto_context_nodes(
    target_nodes: Sequence[dict],
    all_nodes: Sequence[dict],
    limit: int = 24,
) -> list[dict]:
    target_ids = {str(node["node_id"]) for node in target_nodes}
    target_subclasses = {str(node.get("cpc_subclass") or "") for node in target_nodes}
    target_classes = {str(node.get("cpc_class") or "") for node in target_nodes}
    candidates = [node for node in all_nodes if str(node["node_id"]) not in target_ids]
    candidates.sort(
        key=lambda node: (
            0 if str(node.get("cpc_subclass") or "") in target_subclasses else 1,
            0 if str(node.get("cpc_class") or "") in target_classes else 1,
            str(node["node_id"]),
        )
    )
    return candidates[:limit]


def build_uspto_prompt(
    patent_id: str,
    text: str,
    target_nodes: Sequence[dict],
    all_nodes: Sequence[dict],
) -> str:
    target_lines = "\n".join(
        (
            f"{node['node_id']} | {shortened_prompt_label(node['node_name'])} "
            f"| assignment={node.get('cpc_type') or 'unspecified'}"
        )
        for node in target_nodes
    )
    context_nodes = related_uspto_context_nodes(target_nodes, all_nodes)
    if context_nodes:
        context_lines = "\n".join(
            f"{node['node_id']} | {shortened_prompt_label(node['node_name'], 280)}"
            for node in context_nodes
        )
    else:
        context_lines = "(none)"
    return f"""You are analyzing a patent as a team-formation task.

You are given a patent (title + abstract) and a LIST of CPC taxonomy nodes
for this patent. For EACH TARGET node, write a short node-specific technical-
expertise paragraph describing the SINGLE technical facet of this patent
that this node is responsible for. The paragraphs will be embedded and
compared against inventors' historical patent embeddings -- write in a
patent-like technical-expertise style, and make the paragraphs
DISCRIMINATE between nodes.

Patent id: {patent_id}
Title/abstract:
{text}

Target taxonomy nodes (CPC code | name | assignment type):
{target_lines}

Other taxonomy nodes from this patent (context only; do not output):
{context_lines}

REQUIREMENTS:
1. ONE FACET PER NODE. Each paragraph covers only the part of the patent
   tied to this node. Never restate the whole patent in every node.
2. NODES MUST DIFFER. No two paragraphs should be near-identical. Use the
   target and context nodes shown above to push each target toward a distinct facet.
3. A broad node must NOT absorb the content of its more specific siblings.
   Describe the patent's facet at the level of generality that node actually
   owns -- do not pull in sibling specifics.
4. evidence_from_abstract: 1-3 short spans copied VERBATIM from the supplied
   title/abstract. Every evidence string must be an exact substring of the
   supplied text. Do not paraphrase, summarize, insert ellipses, or quote CPC
   labels as evidence. Prefer non-overlapping sentences or clauses across nodes.
   If a sentence genuinely contains two concepts, two nodes may share it but
   must highlight different clauses/aspects.
5. The CPC node name may be used only to identify the technical facet and
   define its scope. Any patent-specific mechanism, component, material,
   process, implementation detail, operating condition, or performance claim
   beyond the CPC label must be supported by verbatim evidence from the supplied
   title/abstract. Do not add plausible domain knowledge that is absent from the
   supplied text. If the evidence for a node is weak, write a short conservative
   role instead of inventing technical details.
6. Avoid phrases like "This task requires an expert who can".
7. Preserve each CPC code exactly as node_id.

OUTPUT -- JSON array, one object per TARGET node:
{{ paper_id, node_id, role_description, evidence_from_abstract }}

Return the JSON array in exactly the same target-node order as the input list."""


def uspto_expanded_node_lines(nodes: Sequence[dict]) -> str:
    return "\n".join(
        (
            f"{node['node_id']} | {shortened_prompt_label(node['node_name'])} "
            f"| level={node.get('node_level', '')} "
            f"| root={int(bool(node.get('is_root')))} "
            f"| direct={int(bool(node.get('is_direct')))} "
            f"| tree_parent_ids={json.dumps(node.get('tree_parent_node_ids') or [], ensure_ascii=False)} "
            f"| covered_direct_cpc={json.dumps(node.get('direct_descendant_node_names') or [], ensure_ascii=False)}"
        )
        for node in nodes
    )


def build_uspto_expanded_prompt_grounded_ancestor_owned(
    patent_id: str,
    text: str,
    target_nodes: Sequence[dict],
    all_nodes: Sequence[dict],
) -> str:
    """Build the DBLP-aligned strict USPTO prompt with CPC subtree ownership."""

    target_lines = uspto_expanded_node_lines(target_nodes)
    target_ids = {str(node["node_id"]) for node in target_nodes}
    # Expanded USPTO repair calls must expose the complete patent-local tree,
    # including roles that were generated earlier. The target/context split
    # controls output membership; it must not hide sibling or ancestor links.
    context_nodes = [
        node for node in all_nodes if str(node["node_id"]) not in target_ids
    ]
    context_lines = (
        uspto_expanded_node_lines(context_nodes) if context_nodes else "(none)"
    )
    allowed_target_ids = json.dumps(
        [str(node["node_id"]) for node in target_nodes],
        ensure_ascii=False,
    )
    return f"""You are analyzing a patent as a team-formation task.

You are given a patent (title + abstract) and a compact patent-local CPC
taxonomy. For EACH TARGET taxonomy node, write a short node-specific
technical-expertise paragraph describing the technical responsibility owned
by that node.

The paragraphs will be embedded and compared against inventors' historical
patent embeddings. Write in a patent-like technical-expertise style.

Patent id: {patent_id}

Title/abstract:
{text}

Target taxonomy nodes:
id | name | level | root | direct | tree_parent_ids | covered_direct_cpc
{target_lines}

Other patent-local taxonomy nodes (context only; do not output):
{context_lines}

The TARGET and context sections together contain the complete patent-local
taxonomy structure. Use all parent, child, sibling, and covered-direct-CPC
information to define the target roles, but output TARGET node ids only. Never
regenerate a context-only node.

REQUIREMENTS:

1. DIRECT NODE ROLE.
   A node with direct=1 owns one direct technical facet of the patent. Write
   only the patent-specific problem, mechanism, component, material, process,
   operating condition, evaluation, or application content tied to that
   assigned CPC concept.

2. ANCESTOR/CONNECTOR OWNERSHIP.
   A node with root=0 and direct=0 is a connector or ancestor. Its role is a
   conservative aggregation of ONLY its listed covered_direct_cpc. Treat that
   list as a closed semantic boundary: do not include concepts belonging only
   to direct nodes outside that list.

3. ANCESTOR/CHILD OVERLAP IS ALLOWED.
   An ancestor should express the shared expertise needed by its own covered
   direct descendants, so it may intentionally overlap semantically with
   those descendants. Do not force a parent away from its children merely to
   make all node texts different. Distinguish sibling nodes and unrelated
   subtrees instead.

4. SINGLE-DESCENDANT CONNECTORS.
   If an ancestor covers only one direct CPC node, write a conservative,
   evidence-grounded broader formulation of that descendant. Do not invent
   mechanisms or applications from the ancestor label.

5. ROOT ROLE.
   A node with root=1 is the whole-patent role. It may summarize the patent's
   central problem and disclosed techniques across direct concepts, but must
   remain supported by the supplied title and abstract.

6. TAXONOMY LABELS DEFINE SCOPE, NOT PATENT FACTS.
   A CPC taxonomy node name or covered_direct_cpc name may identify the
   technical facet and its boundary. Any patent-specific mechanism, component,
   material, process, implementation detail, operating condition, evaluation,
   application, or performance claim beyond those labels must be supported by
   verbatim evidence from the supplied title/abstract.

7. NO PLAUSIBLE DOMAIN COMPLETION.
   Do not add background knowledge that is absent from the supplied text. If
   evidence is weak, write a short conservative role. In particular, do not
   expand a broad or noisy ancestor label into unsupported field-specific
   mechanisms, systems, materials, processes, metrics, or use cases.

8. EVIDENCE.
   evidence_from_abstract must contain 1-3 short spans copied VERBATIM from
   the supplied title/abstract. Every evidence string must be an exact
   substring. Do not paraphrase, summarize, insert ellipses, or use CPC
   taxonomy labels as evidence unless they literally occur in the supplied
   text.

9. ROLE SEPARATION.
   Direct sibling roles and unrelated subtrees must describe different
   facets. Never repeat the whole patent in every node. This separation rule
   does not prohibit the intentional ancestor/descendant overlap described
   above.

10. OUTPUT CONTROL.
    Avoid phrases such as "This task requires an expert who can", "An expert
    is needed to", or "The team member should". Preserve every taxonomy node
    id exactly as node_id.

OUTPUT:

Return a valid JSON array with exactly one object per TARGET taxonomy node:

[
  {{
    "paper_id": "...",
    "node_id": "...",
    "role_description": "...",
    "evidence_from_abstract": ["...", "..."]
  }}
]

Allowed node_id values for this response are exactly:
{allowed_target_ids}

Output exactly {len(target_nodes)} objects. A context-only node_id is invalid.
Return the objects in exactly the same target-node order as the input list.
Return only the JSON array."""


def expanded_node_lines(nodes: Sequence[dict]) -> str:
    return "\n".join(
        (
            f"{idx + 1}. {node['node_id']} | {node['node_name']} "
            f"| root={int(bool(node.get('is_root')))} | direct={int(bool(node.get('is_direct')))} "
            f"| ancestor_depth={node.get('ancestor_depth', '')} "
            f"| tree_parent_ids={json.dumps(node.get('tree_parent_node_ids') or [], ensure_ascii=False)} "
            f"| covered_direct_fos={json.dumps(node.get('direct_descendant_node_names') or [], ensure_ascii=False)}"
        )
        for idx, node in enumerate(nodes)
    )


def expanded_output_schema() -> str:
    return """OUTPUT -- JSON array, one object per node:
{
  "paper_id": "...",
  "node_id": "...",
  "role_description": "...",
  "key_capabilities": ["...", "..."],
  "evidence_from_abstract": ["...", "..."],
  "subtree_scope": "whole_paper | direct_fos | ancestor_subtree",
  "covered_direct_fos": ["..."],
  "distinctive_boundary": "How this role differs from parent/children/siblings"
}

Return only valid JSON."""


def build_expanded_prompt_v2_boundary(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    node_lines = "\n".join(
        (
            f"{idx + 1}. {node['node_id']} | {node['node_name']} "
            f"| root={int(bool(node.get('is_root')))} | direct={int(bool(node.get('is_direct')))} "
            f"| ancestor_depth={node.get('ancestor_depth', '')} "
            f"| tree_parent_ids={json.dumps(node.get('tree_parent_node_ids') or [], ensure_ascii=False)} "
            f"| covered_direct_fos={json.dumps(node.get('direct_descendant_node_names') or [], ensure_ascii=False)}"
        )
        for idx, node in enumerate(nodes)
    )
    return f"""You are analyzing a research paper as a hierarchical team-formation task.

You are given a paper (title + abstract) and an EXPANDED paper-local taxonomy.
The taxonomy nodes include:
- __root__: the whole-paper role.
- Direct FoS nodes observed on the paper.
- Ancestor FoS nodes that cover one or more direct FoS descendants.

For EACH node, write a paper-specific research role description for the subtree
rooted at that node. The text will be embedded and matched to experts' historical
paper embeddings. Make each role useful for distinguishing which expert should
own that subtree. Do NOT decide the final partition; a later model will cut the
tree into responsibility regions.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{node_lines}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. The __root__ role should summarize the paper's overall research contribution
   as a whole-task expert need, not merely restate the title.
3. A direct FoS role should focus on the specific technical facet attached to
   that direct FoS.
4. An ancestor FoS role should synthesize only its listed covered_direct_fos
   descendants into a coherent subtree responsibility. It must not absorb
   unrelated sibling subtrees.
5. The taxonomy may contain noisy or overly broad ancestor labels. Do NOT invent
   an application domain or technical topic solely from an ancestor node name.
   If an ancestor name is not directly supported by the title/abstract, write a
   conservative role grounded in the covered_direct_fos descendants and the
   paper evidence; keep evidence_from_abstract empty if there is no supporting
   span for the ancestor label itself.
6. Roles must be distinct across siblings and across parent/child nodes. The
   parent should describe the broader shared responsibility; the child should
   retain its narrower technical responsibility.
7. Avoid generic phrases such as "This task requires an expert who can".
8. evidence_from_abstract should contain 1-3 short spans or clauses from the
   title/abstract. Use an empty list only when the abstract is unavailable.

{expanded_output_schema()}"""


def build_expanded_prompt_direct_style(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    node_lines = "\n".join(
        f"{node['node_id']} | {node['node_name']} | {node.get('node_level', 'fos')}"
        for node in nodes
    )
    return f"""You are analyzing a research paper as a team-formation task.

You are given a paper (title + abstract) and a LIST of taxonomy nodes
for this paper. For EACH node, write a short node-specific research-
expertise paragraph describing the SINGLE technical facet of this paper
that this node is responsible for. The paragraphs will be embedded and
compared against experts' historical paper embeddings -- write in a
paper-like research-expertise style, and make the paragraphs
DISCRIMINATE between nodes.

Paper id: {paper_id}
Title/abstract:
{text}

Taxonomy nodes (id | name | level):
{node_lines}

REQUIREMENTS:
1. ONE FACET PER NODE. Each paragraph covers only the part of the paper
   tied to this node. Never restate the whole paper in every node.
2. NODES MUST DIFFER. No two paragraphs should be near-identical. Use the
   fact that you see all nodes at once to push each toward a distinct facet.
3. A broad/high-level node must NOT absorb the content of its more specific
   siblings. If a node is broad, describe the paper's facet at the level of
   generality that node actually owns -- do not pull in sibling specifics.
4. evidence_from_abstract: 1-3 short spans. Prefer non-overlapping sentences
   or clauses across nodes. If a sentence genuinely contains two concepts,
   two nodes may share it but must highlight different clauses/aspects.
5. Avoid phrases like "This task requires an expert who can".

OUTPUT -- JSON array, one object per node:
{{ paper_id, node_id, role_description, key_capabilities, evidence_from_abstract }}

Return the JSON array in exactly the same node order as the input list."""


def build_expanded_prompt_v3_retrieval(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    node_lines = "\n".join(
        (
            f"{idx + 1}. {node['node_id']} | {node['node_name']} "
            f"| root={int(bool(node.get('is_root')))} | direct={int(bool(node.get('is_direct')))} "
            f"| tree_parent_ids={json.dumps(node.get('tree_parent_node_ids') or [], ensure_ascii=False)} "
            f"| covered_direct_fos={json.dumps(node.get('direct_descendant_node_names') or [], ensure_ascii=False)}"
        )
        for idx, node in enumerate(nodes)
    )
    return f"""You are writing retrieval-optimized expert-role queries for a research
paper. These role descriptions will be embedded and matched against experts'
historical paper embeddings.

You are given a paper (title + abstract) and a compact paper-local taxonomy.
The taxonomy contains:
- __root__: one whole-paper retrieval query.
- Direct FoS nodes observed on the paper: primary retrieval queries.
- Connector/ancestor nodes: conservative subtree queries that combine only
  their listed covered_direct_fos descendants.

Your main objective is retrieval quality: write role_description text that is
likely to match historical papers by the right expert. Still keep the output
explainable by filling evidence_from_abstract, covered_direct_fos, and
distinctive_boundary.

Paper id: {paper_id}
Title/abstract:
{text}

Taxonomy nodes in required output order:
{node_lines}

ROLE_DESCRIPTION WRITING RULES:
1. Write role_description as a dense expert-profile search query, not as a
   prose explanation of the task. Use paper-specific technical nouns, methods,
   objects, datasets/evaluation terms, and common synonyms when they are
   supported by the title/abstract.
2. Start direct FoS role_description with the node name or a close synonym, then
   add the paper-specific problem/method context. Direct FoS nodes are the main
   retrieval surface; make them concrete and discriminative.
3. For __root__, write a whole-paper expert query covering the central problem,
   methods, technical objects, and evaluation/resource aspects. Do not merely
   restate the title.
4. For connector/ancestor nodes, write only the shared expertise needed for the
   listed covered_direct_fos descendants. If the ancestor label is broad or
   noisy, do not expand it into an unsupported field; anchor the text in the
   descendants and paper evidence.
5. Avoid generic phrases such as "This task requires an expert who can",
   "responsible for", "subtree", "facet", or "team formation". The text should
   read like topics from an expert's publication profile.
6. Keep each role_description to 25-55 words. Prefer keyword-rich, specific
   language over long explanatory sentences.
7. Make sibling roles noticeably different. Do not copy the same whole-paper
   summary into every node.
8. evidence_from_abstract should contain 1-3 short spans or clauses. Use an
   empty list only if the abstract lacks support for this node.
9. distinctive_boundary should briefly say what this role includes and excludes
   relative to nearby parent/child/sibling nodes.

{expanded_output_schema()}"""


def build_expanded_prompt_grounded_balanced(
    paper_id: str,
    text: str,
    nodes: Sequence[dict],
) -> str:
    """Build the user-selected balanced DBLP prompt verbatim."""

    node_lines = "\n".join(
        f"{node['node_id']} | {node['node_name']} | {node.get('node_level', '')}"
        for node in nodes
    )
    return f"""You are analyzing a research paper as a team-formation task.

You are given a paper (title + abstract) and a LIST of taxonomy nodes
for this paper. For EACH node, write a short node-specific research-
expertise paragraph describing the SINGLE technical facet of this paper
that this node is responsible for.

The paragraphs will be embedded and compared against experts'
historical paper embeddings. Write in a paper-like research-expertise
style, and make the paragraphs DISCRIMINATE between nodes.

Paper id: {paper_id}

Title/abstract:
{text}

Taxonomy nodes (id | name | level):
{node_lines}

REQUIREMENTS:

1. ONE FACET PER NODE.
   Each paragraph covers only the part of the paper tied to this node.
   Never restate the whole paper in every node.

2. NODES MUST DIFFER.
   No two paragraphs should be near-identical. Use the fact that you
   see all nodes at once to push each toward a distinct facet.

3. A broad or high-level node must NOT absorb the content of its more
   specific siblings.

   If a node is broad, describe the paper's facet at the level of
   generality that node actually owns. Do not pull in sibling-specific
   content.

4. evidence_from_abstract must contain 1-3 short spans copied VERBATIM
   from the supplied title/abstract.

   Every evidence string must be an exact substring of the supplied
   text. Do not paraphrase, summarize, insert ellipses, or quote taxonomy
   node labels as evidence.

   Prefer non-overlapping sentences or clauses across nodes. If a
   sentence genuinely contains two concepts, two nodes may share it
   but must highlight different clauses or aspects.

5. The taxonomy node name may be used only to identify the technical
   facet and define its scope.

   Any paper-specific mechanism, component, material, method, algorithm,
   dataset, implementation detail, experimental condition, or performance
   claim beyond the taxonomy label must be supported by verbatim evidence
   from the supplied title/abstract.

6. Do not add plausible domain knowledge that is absent from the
   supplied text.

   If the evidence for a node is weak, write a short conservative role
   instead of inventing technical details.

7. Avoid phrases such as:
   "This task requires an expert who can"
   "An expert is needed to"
   "The team member should"

8. Preserve each taxonomy node id exactly as node_id.

OUTPUT:

Return a valid JSON array with exactly one object per taxonomy node:

[
  {{
    "paper_id": "...",
    "node_id": "...",
    "role_description": "...",
    "evidence_from_abstract": ["...", "..."]
  }}
]

Return the objects in exactly the same node order as the input list.
Return only the JSON array."""


def build_expanded_prompt_grounded_ancestor_owned(
    paper_id: str,
    text: str,
    nodes: Sequence[dict],
) -> str:
    """Build the strict DBLP prompt with explicit ancestor subtree ownership."""

    node_lines = "\n".join(
        (
            f"{node['node_id']} | {node['node_name']} "
            f"| level={node.get('node_level', '')} "
            f"| root={int(bool(node.get('is_root')))} "
            f"| direct={int(bool(node.get('is_direct')))} "
            f"| tree_parent_ids={json.dumps(node.get('tree_parent_node_ids') or [], ensure_ascii=False)} "
            f"| covered_direct_fos={json.dumps(node.get('direct_descendant_node_names') or [], ensure_ascii=False)}"
        )
        for node in nodes
    )
    return f"""You are analyzing a research paper as a team-formation task.

You are given a paper (title + abstract) and a compact paper-local taxonomy.
For EACH taxonomy node, write a short node-specific research-expertise
paragraph describing the technical responsibility owned by that node.

The paragraphs will be embedded and compared against experts' historical
paper embeddings. Write in a paper-like research-expertise style.

Paper id: {paper_id}

Title/abstract:
{text}

Taxonomy nodes:
id | name | level | root | direct | tree_parent_ids | covered_direct_fos
{node_lines}

REQUIREMENTS:

1. DIRECT NODE ROLE.
   A node with direct=1 owns one direct technical facet of the paper. Write
   only the paper-specific problem, method, object, data, evaluation, or
   application content tied to that direct concept.

2. ANCESTOR/CONNECTOR OWNERSHIP.
   A node with root=0 and direct=0 is a connector or ancestor. Its role is a
   conservative aggregation of ONLY its listed covered_direct_fos. Treat that
   list as a closed semantic boundary: do not include concepts belonging only
   to direct nodes outside that list.

3. ANCESTOR/CHILD OVERLAP IS ALLOWED.
   An ancestor should express the shared expertise needed by its own covered
   direct descendants, so it may intentionally overlap semantically with
   those descendants. Do not force a parent away from its children merely to
   make all node texts different. Distinguish sibling nodes and unrelated
   subtrees instead.

4. SINGLE-DESCENDANT CONNECTORS.
   If an ancestor covers only one direct FoS, write a conservative,
   evidence-grounded broader formulation of that descendant. Do not invent
   mechanisms or applications from the ancestor label.

5. ROOT ROLE.
   A node with root=1 is the whole-paper role. It may summarize the paper's
   central problem and methods across direct concepts, but must remain
   supported by the supplied title and abstract.

6. TAXONOMY LABELS DEFINE SCOPE, NOT PAPER FACTS.
   A taxonomy node name or covered_direct_fos name may identify the technical
   facet and its boundary. Any paper-specific mechanism, component, material,
   method, algorithm, dataset, implementation detail, experimental condition,
   application, or performance claim beyond those labels must be supported by
   verbatim evidence from the supplied title/abstract.

7. NO PLAUSIBLE DOMAIN COMPLETION.
   Do not add background knowledge that is absent from the supplied text. If
   evidence is weak, write a short conservative role. In particular, do not
   expand a broad or noisy ancestor label into unsupported field-specific
   methods, systems, datasets, metrics, or use cases.

8. EVIDENCE.
   evidence_from_abstract must contain 1-3 short spans copied VERBATIM from
   the supplied title/abstract. Every evidence string must be an exact
   substring. Do not paraphrase, summarize, insert ellipses, or use taxonomy
   labels as evidence unless they literally occur in the supplied text.

9. ROLE SEPARATION.
   Direct sibling roles and unrelated subtrees must describe different
   facets. Never repeat the whole paper in every node. This separation rule
   does not prohibit the intentional ancestor/descendant overlap described
   above.

10. OUTPUT CONTROL.
    Avoid phrases such as "This task requires an expert who can", "An expert
    is needed to", or "The team member should". Preserve every taxonomy node
    id exactly as node_id.

OUTPUT:

Return a valid JSON array with exactly one object per taxonomy node:

[
  {{
    "paper_id": "...",
    "node_id": "...",
    "role_description": "...",
    "evidence_from_abstract": ["...", "..."]
  }}
]

Return the objects in exactly the same node order as the input list.
Return only the JSON array."""


def build_expanded_prompt_retrieval_dense(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    return f"""You are writing node-specific expert-search queries for a research team formation system.

Each output role_description will be embedded and compared with experts' historical paper abstracts.
Optimize the text for TOP-1 retrieval of a real author whose prior papers are semantically close to
that node's contribution in THIS paper.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{expanded_node_lines(nodes)}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. Write role_description as a dense research-expertise paragraph, 45-75 words.
3. Start each role_description with the node name or root scope, then include paper-specific
   method/problem/application terms copied or closely paraphrased from the title/abstract.
4. For direct FoS nodes, combine the FoS label with the most concrete abstract evidence for that
   facet. Avoid generic duties such as coordination, writing, or project management.
5. For ancestor nodes, do not describe the ancestor label alone. Blend only the listed
   covered_direct_fos descendants into one searchable expertise profile.
6. For __root__, describe the whole paper as a global expert profile with core problem, methods,
   data/application domain, and evaluation/use case when available.
7. Make siblings distinct by choosing different technical nouns, verbs, and evidence clauses.
8. evidence_from_abstract should contain 1-3 short exact spans or clauses. Use an empty list only
   when the abstract is unavailable.
9. Avoid phrases like "This task requires", "responsible for", or "expert who can".

{expanded_output_schema()}"""


def build_expanded_prompt_keyword_query(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    return f"""You convert each taxonomy node into a compact semantic search query for finding expert authors.

The search target is an expert's historical paper abstract embedding. The best role_description is not
a prose job description; it is a readable query packed with the exact technical terminology an author
would have used in earlier papers.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{expanded_node_lines(nodes)}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. role_description must be one sentence of 30-55 words with this content mix:
   node label; covered direct FoS labels if any; paper problem/task; main methods/models/operators;
   application/dataset/evaluation terms if present.
3. Use high-information noun phrases from the title/abstract. Prefer "bipolar fuzzy Hamacher
   aggregation operators, MADM, ERP selection" over generic "decision making methods".
4. Direct nodes should be narrow and keyword-rich. Ancestor nodes should be a union of their covered
   direct descendants, not a broad field survey. Root should be the whole-paper query.
5. Do not add external domain facts, unstated algorithms, or generic collaboration language.
6. Keep siblings lexically different: if two nodes share evidence, emphasize different clauses.
7. key_capabilities should be 2-4 short keyword phrases, not full sentences.
8. evidence_from_abstract should contain 1-3 exact spans or clauses.

{expanded_output_schema()}"""


def build_expanded_prompt_balanced_recall(paper_id: str, text: str, nodes: Sequence[dict]) -> str:
    return f"""You generate paper-grounded expertise profiles for expert-author retrieval.

Goal: maximize recall of real team members from per-node TOP-1 matches while keeping the candidate pool
compact. The descriptions should be specific enough to separate different authors, but broad enough to
match a relevant author's older papers that may not use the exact same title wording.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{expanded_node_lines(nodes)}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. role_description should be 35-65 words and include three layers:
   (a) the taxonomy node meaning, (b) the paper-specific contribution, and
   (c) one broader synonym or nearby research phrase if it is clearly implied by the abstract.
3. Direct FoS nodes must stay focused on their own facet. Ancestor nodes must summarize only their
   listed covered_direct_fos descendants. __root__ is a whole-paper author-profile query.
4. Use exact abstract evidence for methods, representations, tasks, datasets, systems, or evaluation.
5. Do not hallucinate unsupported domains from broad ancestor names. If a node label is broad/noisy,
   anchor the text in its covered_direct_fos and abstract evidence.
6. Make parent/child and sibling descriptions retrieval-distinct: one should not be a paraphrase of another.
7. Avoid generic team-formation wording such as "requires an expert", "owner", or "responsibility".
8. evidence_from_abstract should contain 1-3 short exact spans or clauses.

{expanded_output_schema()}"""


def build_expanded_prompt_top1_recall_diverse(
    paper_id: str,
    text: str,
    nodes: Sequence[dict],
) -> str:
    return f"""You generate node-specific expert-search profiles for a per-node TOP-1 team-candidate system.

Evaluation: for each node, the system retrieves exactly ONE best-matching expert from historical-paper
embeddings; then all retrieved experts are unioned and compared with the paper's true authors. Your goal
is to maximize raw recall of true authors, so different nodes should retrieve different plausible
contributors when the paper contains different technical facets.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{expanded_node_lines(nodes)}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. Write each role_description as a 40-70 word expert-search profile grounded in the paper.
3. Strongly diversify sibling and parent/child descriptions. Do not let every node describe the same
   whole-paper contribution or the same dominant method. Each node should point toward a different
   plausible author specialty when the abstract supports it.
4. Direct FoS nodes must use the most specific technical evidence for that node. Ancestor nodes should
   combine only their listed covered_direct_fos descendants and should not collapse into the root.
5. The __root__ role should be broad enough to retrieve an overall paper contributor, but it must not
   repeat the same wording as the strongest child node.
6. Prefer concrete signals that appear in author histories: algorithms, mathematical objects, models,
   datasets, systems, materials, biomedical entities, measurement tasks, evaluation settings, and named
   application domains.
7. Include one broader synonym or neighboring phrase only when it is directly implied by the abstract;
   do not hallucinate unstated methods or domains.
8. Avoid generic team-formation wording such as "requires an expert", "responsible for", "owner", or
   "collaboration".
9. evidence_from_abstract should contain 1-3 short exact spans or clauses.

{expanded_output_schema()}"""


def build_expanded_prompt_evidence_facets(
    paper_id: str,
    text: str,
    nodes: Sequence[dict],
) -> str:
    return f"""You turn a paper-local taxonomy into evidence-separated expert retrieval queries.

The downstream system takes each node's role_description, embeds it, retrieves the single nearest
expert-node, and unions those experts. To improve recall, make the node descriptions cover different
evidence facets of the abstract instead of paraphrasing one generic summary.

Paper id: {paper_id}
Title/abstract:
{text}

Expanded taxonomy nodes in required output order:
{expanded_node_lines(nodes)}

REQUIREMENTS:
1. Return exactly one JSON object for every input node, in the same order.
2. For each node, choose a distinct abstract evidence facet first; then write role_description around
   that facet plus the node label. Use 35-65 words.
3. If two nodes share the same evidence sentence, emphasize different clauses: method vs application,
   theory vs experiment, model vs data, system vs evaluation, or domain vs algorithm.
4. Direct FoS nodes should be narrow and concrete. Ancestor nodes should summarize the shared evidence
   among their covered_direct_fos descendants. Root should summarize the full paper but preserve
   terminology from multiple facets, not just the highest-weight node.
5. Do not create unsupported topics from broad ancestor labels. When an ancestor label is noisy, anchor
   it in covered_direct_fos and exact abstract wording.
6. Use author-history-friendly terminology: field names, tasks, methods, equations/operators,
   representations, instruments, datasets, applications, and evaluation criteria.
7. Avoid generic wording such as "expertise in research", "team member", "responsibility", or
   "this task requires".
8. evidence_from_abstract must contain the exact span(s) that guided the description.

{expanded_output_schema()}"""


def build_expanded_prompt(
    paper_id: str,
    text: str,
    nodes: Sequence[dict],
    variant: str = "v2_boundary",
) -> str:
    if variant == "retrieval_dense":
        return build_expanded_prompt_retrieval_dense(paper_id, text, nodes)
    if variant == "keyword_query":
        return build_expanded_prompt_keyword_query(paper_id, text, nodes)
    if variant == "balanced_recall":
        return build_expanded_prompt_balanced_recall(paper_id, text, nodes)
    if variant == "top1_recall_diverse":
        return build_expanded_prompt_top1_recall_diverse(paper_id, text, nodes)
    if variant == "evidence_facets":
        return build_expanded_prompt_evidence_facets(paper_id, text, nodes)
    if variant == "direct_style":
        return build_expanded_prompt_direct_style(paper_id, text, nodes)
    if variant == "v3_retrieval":
        return build_expanded_prompt_v3_retrieval(paper_id, text, nodes)
    if variant == "grounded_balanced":
        return build_expanded_prompt_grounded_balanced(paper_id, text, nodes)
    if variant == "grounded_ancestor_owned":
        return build_expanded_prompt_grounded_ancestor_owned(paper_id, text, nodes)
    return build_expanded_prompt_v2_boundary(paper_id, text, nodes)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


def read_tasks(args: argparse.Namespace) -> List[dict]:
    rows: List[dict] = []
    input_objects: list[dict] = []
    for obj in iter_jsonl(Path(args.sample_jsonl)):
        input_objects.append(obj)
        if args.limit > 0 and len(input_objects) >= args.limit:
            break

    domains = [detect_taxonomy_domain(obj, args.taxonomy_domain) for obj in input_objects]
    if (
        args.node_scope == "expanded"
        and "uspto" in domains
        and args.expanded_prompt_variant != "grounded_ancestor_owned"
    ):
        raise ValueError(
            "USPTO expanded roles use the DBLP-aligned grounded_ancestor_owned "
            "prompt; pass --expanded-prompt-variant grounded_ancestor_owned."
        )

    name_to_fos_id: dict[str, str] = {}
    id_to_name: dict[str, str] = {}
    id_to_level: dict[str, int] = {}
    child_to_parents: dict[str, set[str]] = {}
    if args.node_scope == "expanded" and "dblp" in domains:
        name_to_fos_id, id_to_name, id_to_level = load_fos_maps(Path(args.fos_map))
        child_to_parents = load_child_to_parents(Path(args.taxonomy_edges))

    wanted_cpc_codes: set[str] = set()
    for obj, domain in zip(input_objects, domains):
        if domain == "uspto":
            codes = uspto_cpc_codes(obj)
            if not codes:
                paper_id = str(obj.get("paper_id") or obj.get("patent_id") or "")
                raise ValueError(
                    f"USPTO task {paper_id} has no stable CPC codes. Use the native "
                    "uspto_role_temporal_splits_with_abstracts JSONL containing "
                    "cpc_groups, not the title-only DBLP-schema export."
                )
            wanted_cpc_codes.update(codes)
    if wanted_cpc_codes:
        (
            cpc_labels,
            cpc_subclass_labels,
            cpc_class_labels,
            cpc_section_labels,
        ) = load_cpc_taxonomy_labels(Path(args.cpc_title_tsv), wanted_cpc_codes)
    else:
        cpc_labels = {}
        cpc_subclass_labels = {}
        cpc_class_labels = {}
        cpc_section_labels = {}

    for obj, domain in zip(input_objects, domains):
        paper_id = str(obj.get("id") or obj.get("paper_id") or "").strip()
        text = title_abstract(obj)
        if domain == "uspto" and args.node_scope == "expanded":
            nodes = extract_expanded_uspto_nodes(
                obj,
                max_nodes=args.max_nodes_per_paper,
                min_weight=args.min_fos_weight,
                cpc_labels=cpc_labels,
                cpc_subclass_labels=cpc_subclass_labels,
                cpc_class_labels=cpc_class_labels,
                cpc_section_labels=cpc_section_labels,
                include_root_role=args.include_root_role,
                ancestor_min_covered_direct=args.ancestor_min_covered_direct,
                expanded_node_policy=args.expanded_node_policy,
            )
        elif domain == "uspto":
            nodes = extract_uspto_nodes(
                obj,
                max_nodes=args.max_nodes_per_paper,
                min_weight=args.min_fos_weight,
                cpc_labels=cpc_labels,
            )
        elif args.node_scope == "expanded":
            nodes = extract_expanded_nodes(
                obj,
                max_nodes=args.max_nodes_per_paper,
                min_weight=args.min_fos_weight,
                name_to_fos_id=name_to_fos_id,
                id_to_name=id_to_name,
                id_to_level=id_to_level,
                child_to_parents=child_to_parents,
                include_root_role=args.include_root_role,
                ancestor_min_covered_direct=args.ancestor_min_covered_direct,
                expanded_node_policy=args.expanded_node_policy,
            )
        else:
            nodes = extract_nodes(
                obj,
                max_nodes=args.max_nodes_per_paper,
                min_weight=args.min_fos_weight,
            )
        if not paper_id or not text or not nodes:
            continue
        rows.append(
            {
                "paper_id": paper_id,
                "title": str(obj.get("title", "")).strip(),
                "year": obj.get("year"),
                "author_count": len(obj.get("authors") or obj.get("team_members") or []),
                "domain": domain,
                "nodes": nodes,
                "_text": text,
            }
        )
    return rows


def node_chunks(nodes: Sequence[dict], chunk_size: int) -> list[list[dict]]:
    if chunk_size <= 0 or len(nodes) <= chunk_size:
        return [list(nodes)]
    return [list(nodes[start : start + chunk_size]) for start in range(0, len(nodes), chunk_size)]


def request_chunk_size(args: argparse.Namespace, task: Mapping[str, object]) -> int:
    if args.nodes_per_request > 0:
        return args.nodes_per_request
    return 16 if task.get("domain") == "uspto" else 0


def build_request(
    args: argparse.Namespace,
    task: dict,
    nodes: Sequence[dict],
    request_index: int,
    request_count: int,
) -> dict:
    text = str(task["_text"])
    if task.get("domain") == "uspto" and args.node_scope == "expanded":
        prompt = build_uspto_expanded_prompt_grounded_ancestor_owned(
            task["paper_id"],
            text,
            nodes,
            task["nodes"],
        )
    elif task.get("domain") == "uspto":
        prompt = build_uspto_prompt(task["paper_id"], text, nodes, task["nodes"])
    elif args.node_scope == "expanded":
        prompt = build_expanded_prompt(
            task["paper_id"],
            text,
            nodes,
            variant=args.expanded_prompt_variant,
        )
    else:
        prompt = build_prompt(task["paper_id"], text, nodes)
    return {
        "paper_id": task["paper_id"],
        "title": task["title"],
        "year": task["year"],
        "author_count": task["author_count"],
        "domain": task["domain"],
        "request_index": request_index,
        "request_count": request_count,
        "all_node_count": len(task["nodes"]),
        "nodes": list(nodes),
        "prompt": prompt,
    }


def build_requests(args: argparse.Namespace, tasks: Sequence[dict]) -> list[dict]:
    requests: list[dict] = []
    for task in tasks:
        chunks = node_chunks(task["nodes"], request_chunk_size(args, task))
        requests.extend(
            build_request(args, task, nodes, idx, len(chunks))
            for idx, nodes in enumerate(chunks, start=1)
        )
    return requests


def build_pending_requests(
    args: argparse.Namespace,
    tasks: Sequence[dict],
    prompt_rows: Sequence[dict],
    done_nodes_by_paper: Mapping[str, set[str]],
) -> list[dict]:
    """Build restart work while grouping partial USPTO tasks into one call.

    A fresh USPTO task still uses the normal bounded chunks. Once any node for
    a USPTO task has been saved, all remaining nodes for that task are combined
    into one repair request. ``build_request`` continues to receive the full
    task, so its expanded prompt shows the complete taxonomy while asking the
    model to output only the missing target nodes.
    """

    requests_by_paper: dict[str, list[dict]] = {}
    for request in prompt_rows:
        requests_by_paper.setdefault(str(request["paper_id"]), []).append(request)

    pending: list[dict] = []
    for task in tasks:
        paper_id = str(task["paper_id"])
        done_nodes = done_nodes_by_paper.get(paper_id, set())
        if task.get("domain") == "uspto" and done_nodes:
            missing_nodes = [
                node
                for node in task["nodes"]
                if str(node["node_id"]) not in done_nodes
            ]
            if missing_nodes:
                pending.append(
                    build_request(
                        args,
                        task,
                        missing_nodes,
                        request_index=1,
                        request_count=1,
                    )
                )
            continue

        for request in requests_by_paper.get(paper_id, []):
            missing_nodes = [
                node
                for node in request["nodes"]
                if str(node["node_id"]) not in done_nodes
            ]
            if not missing_nodes:
                continue
            if len(missing_nodes) == len(request["nodes"]):
                pending.append(request)
                continue
            pending.append(
                build_request(
                    args,
                    task,
                    missing_nodes,
                    request["request_index"],
                    request["request_count"],
                )
            )
    return pending


def build_client(args: argparse.Namespace):
    if args.backend == "template":
        return None

    if args.backend == "together":
        from together import Together

        api_key = args.api_key or os.environ.get("TOGETHER_API_KEY", "")
        return Together(api_key=api_key) if api_key else Together()

    from openai import OpenAI

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    return OpenAI(api_key=api_key) if api_key else OpenAI()


def extract_json_array(text: str) -> list:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    candidates = [cleaned]
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if match and match.group(0) != cleaned:
        candidates.append(match.group(0))

    obj = None
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
        # GPT-OSS sometimes copies LaTeX/code backslashes into JSON strings
        # without escaping them. Preserve the literal text while repairing
        # only sequences that JSON itself cannot interpret.
        repaired_parts: list[str] = []
        index = 0
        while index < len(candidate):
            char = candidate[index]
            if char != "\\":
                repaired_parts.append(char)
                index += 1
                continue
            if index + 1 >= len(candidate):
                repaired_parts.append("\\\\")
                index += 1
                continue
            next_char = candidate[index + 1]
            if next_char in '"\\/bfnrt':
                repaired_parts.append(candidate[index : index + 2])
                index += 2
                continue
            if (
                next_char == "u"
                and index + 5 < len(candidate)
                and re.fullmatch(r"[0-9a-fA-F]{4}", candidate[index + 2 : index + 6])
            ):
                repaired_parts.append(candidate[index : index + 6])
                index += 6
                continue
            repaired_parts.append("\\\\")
            index += 1
        repaired = "".join(repaired_parts)
        try:
            obj = json.loads(repaired)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
    if obj is None:
        if last_error is not None:
            raise last_error
        raise ValueError("LLM response does not contain a JSON array")
    if not isinstance(obj, list):
        raise ValueError("LLM response is not a JSON array")
    return obj


def call_llm(
    client,
    args: argparse.Namespace,
    prompt: str,
) -> tuple[list, dict[str, object]]:
    request = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": prompt},
        ],
    }
    openai_model = args.backend == "openai" and args.model.lower().startswith("gpt-5")
    if openai_model:
        request["max_completion_tokens"] = args.max_tokens
        if args.temperature != 0.0:
            request["temperature"] = args.temperature
    else:
        request["temperature"] = args.temperature
        request["max_tokens"] = args.max_tokens
        if args.backend == "together" and args.reasoning_effort != "default":
            request["reasoning_effort"] = args.reasoning_effort

    started = time.monotonic()
    response_headers: Mapping[str, str] = {}
    if args.backend == "openai":
        raw_response = client.chat.completions.with_raw_response.create(**request)
        response = raw_response.parse()
        response_headers = raw_response.headers
    else:
        response = client.chat.completions.create(**request)
    elapsed_seconds = time.monotonic() - started

    usage = getattr(response, "usage", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    reasoning_tokens = int(
        getattr(completion_details, "reasoning_tokens", 0)
        or getattr(usage, "reasoning_tokens", 0)
        or 0
    )
    cached_input_tokens = int(
        getattr(prompt_details, "cached_tokens", 0)
        or getattr(usage, "cached_tokens", 0)
        or 0
    )
    metadata = {
        "response_id": str(getattr(response, "id", "") or ""),
        "elapsed_seconds": elapsed_seconds,
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "reasoning_tokens": reasoning_tokens,
        "cached_input_tokens": cached_input_tokens,
        "rate_limit_requests": str(response_headers.get("x-ratelimit-limit-requests", "")),
        "rate_limit_tokens": str(response_headers.get("x-ratelimit-limit-tokens", "")),
        "rate_limit_remaining_requests": str(
            response_headers.get("x-ratelimit-remaining-requests", "")
        ),
        "rate_limit_remaining_tokens": str(
            response_headers.get("x-ratelimit-remaining-tokens", "")
        ),
        "rate_limit_reset_requests": str(
            response_headers.get("x-ratelimit-reset-requests", "")
        ),
        "rate_limit_reset_tokens": str(
            response_headers.get("x-ratelimit-reset-tokens", "")
        ),
    }
    return extract_json_array(response.choices[0].message.content), metadata


def call_with_retry(client, args: argparse.Namespace, prompt: str, result_transform=None):
    last_error = None
    for attempt in range(1, args.retry + 1):
        try:
            result, metadata = call_llm(client, args, prompt)
            transformed = result_transform(result) if result_transform else result
            metadata["attempt"] = attempt
            return transformed, metadata
        except Exception as exc:  # noqa: BLE001 - keep retry diagnostics simple
            last_error = exc
            if attempt >= args.retry:
                raise
            time.sleep(args.retry_sleep)
    raise RuntimeError(f"LLM generation failed: {last_error}")


def template_result(paper: dict, node: dict) -> dict:
    title = str(paper.get("title") or "").strip()
    node_name = str(node.get("node_name") or "").strip()
    if paper.get("domain") == "uspto":
        role_description = (
            f"Patent-development expertise in {node_name}, applied to {title!r}."
            " This facet covers the node-specific mechanism, component, process,"
            " material, operating constraint, and application terminology disclosed"
            " by the patent, while keeping adjacent CPC responsibilities separate."
        )
        capabilities = []
    else:
        role_description = (
            f"Research expertise focused on {node_name} for the paper"
            f" {title!r}. This role covers the node-specific technical facet of the"
            " work, including the relevant methods, domain concepts, experimental"
            " setting, and terminology associated with this node, while leaving"
            " other paper facets to separate task-node roles."
        )
        capabilities = [
            f"{node_name} research expertise",
            "paper-specific technical interpretation",
            "role-aware team formation evidence matching",
        ]
    return {
        "paper_id": paper["paper_id"],
        "node_id": node["node_id"],
        "role_description": role_description,
        "key_capabilities": capabilities,
        "evidence_from_abstract": [title] if title else [],
        "subtree_scope": "whole_paper"
        if node.get("is_root")
        else ("direct_fos" if node.get("is_direct") else "ancestor_subtree"),
        "covered_direct_fos": node.get("direct_descendant_node_names") or [],
        "distinctive_boundary": "Template fallback; no LLM boundary generated.",
    }


def canonical_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def resolve_node_id(node_id: str, expected: Dict[str, dict]) -> str:
    if node_id in expected:
        return node_id

    canonical = canonical_id(node_id)
    cpc_suffix_matches = [
        expected_id
        for expected_id in expected
        if expected_id.startswith("cpc::")
        and canonical_id(expected_id.rsplit("::", 1)[-1]) == canonical
    ]
    if len(cpc_suffix_matches) == 1:
        return cpc_suffix_matches[0]

    canonical_matches = [
        expected_id
        for expected_id in expected
        if canonical_id(expected_id) == canonical
    ]
    if len(canonical_matches) == 1:
        return canonical_matches[0]

    scored = [
        (difflib.SequenceMatcher(a=canonical, b=canonical_id(expected_id)).ratio(), expected_id)
        for expected_id in expected
    ]
    scored.sort(reverse=True)
    if scored and scored[0][0] >= 0.9 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]

    raise KeyError(node_id)


def normalize_result(obj: dict, paper: dict, input_nodes: Sequence[dict]) -> dict:
    expected = {node["node_id"]: node for node in input_nodes}
    raw_node_id = str(obj.get("node_id", "")).strip()
    try:
        node_id = resolve_node_id(raw_node_id, expected)
    except KeyError:
        raise ValueError(f"Unexpected node_id for paper {paper['paper_id']}: {raw_node_id}")
    role_description = str(obj.get("role_description") or "").strip()
    if not role_description:
        raise ValueError(f"Missing role_description for paper={paper['paper_id']} node={node_id}")
    key_capabilities = obj.get("key_capabilities")
    evidence = obj.get("evidence_from_abstract")
    node = expected[node_id]
    record = {
        "id": f"{paper['paper_id']}::{node_id}",
        "paper_id": paper["paper_id"],
        "node_id": node_id,
        "node_name": node["node_name"],
        "node_level": node.get("node_level", "fos"),
        "node_weight": node["node_weight"],
        "is_root": bool(node.get("is_root", False)),
        "is_direct": bool(node.get("is_direct", False)),
        "ancestor_depth": node.get("ancestor_depth", 0),
        "tree_parent_node_ids": node.get("tree_parent_node_ids") or [],
        "direct_descendant_node_ids": node.get("direct_descendant_node_ids") or [],
        "direct_descendant_node_names": node.get("direct_descendant_node_names") or [],
        "role_description": role_description,
        "key_capabilities": [str(x) for x in key_capabilities]
        if isinstance(key_capabilities, list)
        else [],
        "evidence_from_abstract": [str(x) for x in evidence]
        if isinstance(evidence, list)
        else [],
        "subtree_scope": str(obj.get("subtree_scope") or "").strip(),
        "covered_direct_fos": [str(x) for x in obj.get("covered_direct_fos")]
        if isinstance(obj.get("covered_direct_fos"), list)
        else [],
        "distinctive_boundary": str(obj.get("distinctive_boundary") or "").strip(),
    }
    if paper.get("domain") == "uspto":
        record.update(
            {
                "domain": "uspto",
                "cpc_type": str(node.get("cpc_type") or ""),
                "cpc_section": str(node.get("cpc_section") or ""),
                "cpc_class": str(node.get("cpc_class") or ""),
                "cpc_subclass": str(node.get("cpc_subclass") or ""),
            }
        )
        record.pop("key_capabilities", None)
    return record


def normalize_available_results(
    results: object,
    paper: dict,
    input_nodes: Sequence[dict],
) -> tuple[list[dict], list[dict], list[str]]:
    """Keep every valid requested node without making the batch all-or-nothing.

    LLMs sometimes omit one requested node, duplicate another, or emit a
    context-only node. Those errors must not discard valid roles for the other
    requested nodes. The first valid result for each requested node wins, and
    returned records are ordered like ``input_nodes`` for deterministic output.
    """

    if not isinstance(results, list):
        raise ValueError(f"Expected a JSON array, got {type(results).__name__}")

    accepted_by_node: dict[str, tuple[dict, dict]] = {}
    ignored: list[str] = []
    for index, obj in enumerate(results):
        if not isinstance(obj, dict):
            ignored.append(f"output[{index}] is not a JSON object")
            continue
        try:
            record = normalize_result(obj, paper, input_nodes)
        except ValueError as exc:
            ignored.append(str(exc))
            continue
        node_id = str(record["node_id"])
        if node_id in accepted_by_node:
            ignored.append(
                f"Duplicate node_id for paper {paper['paper_id']}: {node_id}"
            )
            continue
        accepted_by_node[node_id] = (obj, record)

    accepted_results: list[dict] = []
    normalized: list[dict] = []
    for node in input_nodes:
        pair = accepted_by_node.get(str(node["node_id"]))
        if pair is None:
            continue
        raw_result, record = pair
        accepted_results.append(raw_result)
        normalized.append(record)
    return accepted_results, normalized, ignored


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = read_tasks(args)
    prompt_rows = build_requests(args, tasks)
    prompts_path = out_dir / "stage1_task_node_role_prompts.jsonl"
    write_jsonl(prompts_path, prompt_rows)
    print(f"prompts={prompts_path}")
    print(
        f"papers={len(tasks)} nodes={sum(len(row['nodes']) for row in tasks)} "
        f"requests={len(prompt_rows)}",
        flush=True,
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "sample_jsonl": args.sample_jsonl,
                "out_dir": args.out_dir,
                "limit": args.limit,
                "max_nodes_per_paper": args.max_nodes_per_paper,
                "min_fos_weight": args.min_fos_weight,
                "taxonomy_domain": args.taxonomy_domain,
                "cpc_title_tsv": args.cpc_title_tsv,
                "nodes_per_request": args.nodes_per_request,
                "node_scope": args.node_scope,
                "expanded_node_policy": args.expanded_node_policy,
                "expanded_prompt_variant": args.expanded_prompt_variant,
                "include_root_role": args.include_root_role,
                "ancestor_min_covered_direct": args.ancestor_min_covered_direct,
                "fos_map": args.fos_map,
                "taxonomy_edges": args.taxonomy_edges,
                "generate": args.generate,
                "backend": args.backend,
                "model": args.model,
                "temperature": args.temperature,
                "reasoning_effort": args.reasoning_effort,
                "max_tokens": args.max_tokens,
                "retry": args.retry,
                "retry_sleep": args.retry_sleep,
                "sleep_seconds": args.sleep_seconds,
                "workers": args.workers,
                "progress_every": args.progress_every,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not args.generate:
        print("dry_run=1")
        return

    desc_path = out_dir / "stage1_task_node_role_descriptions.jsonl"
    raw_path = out_dir / "stage1_task_node_role_descriptions_raw_by_paper.jsonl"

    done_nodes_by_paper: dict[str, set[str]] = {}
    if desc_path.exists():
        for row in iter_jsonl(desc_path):
            paper_id = str(row.get("paper_id", "")).strip()
            node_id = str(row.get("node_id", "")).strip()
            if paper_id and node_id:
                done_nodes_by_paper.setdefault(paper_id, set()).add(node_id)
    already_done_nodes = sum(len(nodes) for nodes in done_nodes_by_paper.values())
    if already_done_nodes:
        print(f"resume=1 already_done_nodes={already_done_nodes}")

    task_by_paper = {task["paper_id"]: task for task in tasks}
    pending = build_pending_requests(
        args,
        tasks,
        prompt_rows,
        done_nodes_by_paper,
    )

    client = build_client(args) if pending else None
    print(f"to_generate_requests={len(pending)} workers={args.workers}", flush=True)

    import threading

    write_lock = threading.Lock()
    counter = {
        "done": 0,
        "api_calls": 0,
        "nodes": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cached_input_tokens": 0,
        "elapsed_seconds": 0.0,
    }
    failures: List[str] = []

    def process(row: dict) -> None:
        request_label = f"{row['paper_id']}#{row['request_index']}"
        remaining_nodes = list(row["nodes"])
        task = task_by_paper[row["paper_id"]]
        last_error = ""

        # A structural retry contains only nodes that have not produced a valid
        # role yet. Valid records are flushed after every response, so an
        # interruption or a later resume never pays for them again.
        for attempt in range(1, args.retry + 1):
            attempt_row = build_request(
                args,
                task,
                remaining_nodes,
                row["request_index"],
                row["request_count"],
            )
            call_metadata = {
                "response_id": "",
                "elapsed_seconds": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "cached_input_tokens": 0,
                "attempt": attempt,
            }
            try:
                if args.backend == "template":
                    results = [
                        template_result(attempt_row, node)
                        for node in attempt_row["nodes"]
                    ]
                else:
                    results, call_metadata = call_llm(
                        client,
                        args,
                        attempt_row["prompt"],
                    )
                    call_metadata["attempt"] = attempt
                accepted_results, normalized, ignored = normalize_available_results(
                    results,
                    attempt_row,
                    attempt_row["nodes"],
                )
                if row.get("domain") != "uspto" and args.expanded_prompt_variant in {
                    "grounded_balanced",
                    "grounded_ancestor_owned",
                }:
                    for record in normalized:
                        record.pop("key_capabilities", None)
            except Exception as exc:  # noqa: BLE001 - retry only the still-missing nodes
                last_error = str(exc)
                with write_lock:
                    print(
                        f"RETRY request={request_label} attempt={attempt}/{args.retry} "
                        f"missing_nodes={len(remaining_nodes)} error={exc}",
                        flush=True,
                    )
                if attempt < args.retry and args.retry_sleep > 0:
                    time.sleep(args.retry_sleep)
                continue

            accepted_ids = {str(record["node_id"]) for record in normalized}
            remaining_nodes = [
                node
                for node in remaining_nodes
                if str(node["node_id"]) not in accepted_ids
            ]
            remaining_ids = [str(node["node_id"]) for node in remaining_nodes]

            with write_lock:
                raw_out.write(
                    json.dumps(
                        {
                            "paper_id": row["paper_id"],
                            "request_index": row["request_index"],
                            "request_count": row["request_count"],
                            "attempt": attempt,
                            "node_ids": [
                                node["node_id"] for node in attempt_row["nodes"]
                            ],
                            "accepted_node_ids": sorted(accepted_ids),
                            "missing_node_ids": remaining_ids,
                            "ignored_outputs": ignored,
                            "results": results,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                raw_out.flush()
                metrics_out.write(
                    json.dumps(
                        {
                            "paper_id": row["paper_id"],
                            "request_index": row["request_index"],
                            "request_count": row["request_count"],
                            "requested_node_count": len(attempt_row["nodes"]),
                            "node_count": len(normalized),
                            "remaining_node_count": len(remaining_nodes),
                            **call_metadata,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                metrics_out.flush()
                for record in normalized:
                    desc_out.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                desc_out.flush()

                counter["api_calls"] += 1
                counter["nodes"] += len(normalized)
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "reasoning_tokens",
                    "cached_input_tokens",
                ):
                    counter[key] += int(call_metadata.get(key, 0) or 0)
                counter["elapsed_seconds"] += float(
                    call_metadata.get("elapsed_seconds", 0.0) or 0.0
                )
                if remaining_nodes:
                    print(
                        f"PARTIAL request={request_label} attempt={attempt}/{args.retry} "
                        f"accepted_nodes={len(normalized)} "
                        f"remaining_nodes={len(remaining_nodes)} "
                        f"ignored_outputs={len(ignored)}",
                        flush=True,
                    )

            if not remaining_nodes:
                break
            if attempt < args.retry and args.retry_sleep > 0:
                time.sleep(args.retry_sleep)

        with write_lock:
            counter["done"] += 1
            if remaining_nodes:
                failures.append(request_label)
                missing_ids = [str(node["node_id"]) for node in remaining_nodes]
                suffix = f" last_error={last_error}" if last_error else ""
                print(
                    f"FAILED request={request_label} "
                    f"missing_node_ids={missing_ids}{suffix}",
                    flush=True,
                )
            if args.progress_every > 0 and (
                counter["done"] == len(pending)
                or counter["done"] % args.progress_every == 0
            ):
                print(
                    f"progress_requests={counter['done']}/{len(pending)} "
                    f"api_calls={counter['api_calls']} "
                    f"generated_nodes={counter['nodes']} paper={row['paper_id']} "
                    f"chunk={row['request_index']}/{row['request_count']} "
                    f"prompt_tokens={counter['prompt_tokens']} "
                    f"completion_tokens={counter['completion_tokens']}",
                    flush=True,
                )

    metrics_path = out_dir / "api_call_metrics.jsonl"
    with (
        desc_path.open("a", encoding="utf-8") as desc_out,
        raw_path.open("a", encoding="utf-8") as raw_out,
        metrics_path.open("a", encoding="utf-8") as metrics_out,
    ):
        if args.workers <= 1:
            for row in pending:
                process(row)
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(process, pending):
                    pass

    print(f"raw={raw_path}")
    print(f"descriptions={desc_path}")
    print(f"api_metrics={metrics_path}")
    if counter["api_calls"]:
        print(
            f"run_prompt_tokens={counter['prompt_tokens']} "
            f"run_completion_tokens={counter['completion_tokens']} "
            f"run_reasoning_tokens={counter['reasoning_tokens']} "
            f"run_cached_input_tokens={counter['cached_input_tokens']} "
            f"mean_api_call_seconds="
            f"{counter['elapsed_seconds'] / counter['api_calls']:.3f}"
        )
    expected_ids = {
        f"{task['paper_id']}::{node['node_id']}"
        for task in tasks
        for node in task["nodes"]
    }
    observed_ids: list[str] = []
    if desc_path.exists():
        observed_ids = [
            str(row.get("id") or "")
            for row in iter_jsonl(desc_path)
            if str(row.get("id") or "")
        ]
    observed_set = set(observed_ids)
    print(
        f"expected_nodes={len(expected_ids)} observed_nodes={len(observed_set)} "
        f"missing_nodes={len(expected_ids - observed_set)} "
        f"duplicate_rows={len(observed_ids) - len(observed_set)}"
    )
    if failures:
        print(f"failed_requests={len(failures)} rerun same command to resume")


if __name__ == "__main__":
    main()
