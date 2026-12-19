#!/usr/bin/env python3
"""Evaluate Table-3 structured-quality metrics from native-size assignments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage1_smoke_training import (  # noqa: E402
    load_author_node_history_weights_from_paper_fos,
)


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    role_records_jsonl: Path
    history_author_papers_tsv: Path
    history_ids_tsv: Path
    history_paper_fos_weights_tsv: Path
    taxonomy_edges: Path


@dataclass(frozen=True)
class MethodInput:
    dataset: str
    method: str
    assignment_path: Path
    format: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assignment-dir",
        type=Path,
        default=ROOT / "results/baselines/assignments",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs/structured_quality_native_assignments",
    )
    parser.add_argument(
        "--include-taxaresp-dblp",
        action="store_true",
        help="Also evaluate the current final DBLP TaxaResp native regions.",
    )
    parser.add_argument(
        "--include-taxaresp-uspto",
        action="store_true",
        help="Also evaluate the current final USPTO TaxaResp native regions.",
    )
    parser.add_argument(
        "--taxaresp-dblp",
        action="append",
        default=[],
        metavar="METHOD=OUTPUT_DIR",
        help=(
            "Evaluate an additional DBLP TaxaResp-style output directory "
            "containing native_size_predictions.jsonl and region_assignments.tsv. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--taxaresp-uspto",
        action="append",
        default=[],
        metavar="METHOD=OUTPUT_DIR",
        help=(
            "Evaluate an additional USPTO TaxaResp-style output directory "
            "containing native_size_predictions.jsonl and region_assignments.tsv. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--only-taxaresp",
        action="store_true",
        help="Skip the built-in flat baselines and evaluate only TaxaResp inputs.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def read_first_tsv_column(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        return [str(row[0]) for row in reader if row]


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def dataset_paths() -> dict[str, DatasetPaths]:
    dblp_roles = (
        ROOT
        / "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned"
        / "test_2019_500_hist_ge5"
    )
    dblp_history = (
        ROOT
        / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
        / "test_history_embedding_inputs"
    )
    dblp_history_embeddings = (
        ROOT
        / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
        / "test_history_embeddings_openai"
    )
    uspto_roles = (
        ROOT
        / "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned"
        / "test_2019_500_hist_ge5"
    )
    uspto_history = (
        ROOT
        / "outputs/uspto_teamformationdata_test_2019"
        / "expert_history_inputs"
    )
    return {
        "dblp": DatasetPaths(
            dataset="dblp",
            role_records_jsonl=dblp_roles
            / "stage1_task_node_role_descriptions.jsonl",
            history_author_papers_tsv=dblp_history / "author_history_papers.tsv",
            history_ids_tsv=dblp_history_embeddings
            / "history_paper_embedding_ids.tsv",
            history_paper_fos_weights_tsv=dblp_history
            / "history_paper_fos_weights.tsv",
            taxonomy_edges=ROOT.parent / "data/dblp/13.FieldOfStudyChildren.nt",
        ),
        "uspto": DatasetPaths(
            dataset="uspto",
            role_records_jsonl=uspto_roles
            / "stage1_task_node_role_descriptions.jsonl",
            history_author_papers_tsv=uspto_history / "author_history_papers.tsv",
            history_ids_tsv=uspto_history / "history_paper_embedding_ids.tsv",
            history_paper_fos_weights_tsv=uspto_history
            / "history_paper_fos_weights.tsv",
            taxonomy_edges=ROOT
            / "outputs/stage1_grounded_ancestor_owned_inputs/uspto/history_inputs"
            / "cpc_taxonomy_edges.tsv",
        ),
    }


def method_inputs(
    assignment_dir: Path,
    include_taxaresp_dblp: bool,
    include_taxaresp_uspto: bool,
    extra_taxaresp_dblp: Sequence[str] = (),
    extra_taxaresp_uspto: Sequence[str] = (),
    only_taxaresp: bool = False,
) -> list[MethodInput]:
    inputs = [] if only_taxaresp else [
        MethodInput(
            "dblp",
            "RarestFirst",
            assignment_dir
            / "RarestFirst-dblp-large_weight-implicit-assignments.jsonl",
            "rarest_skill",
        ),
        MethodInput(
            "dblp",
            "vBnn + FHA",
            assignment_dir
            / "vBnn-dblp-native_stored100-fha-m3-assignments.jsonl",
            "fha",
        ),
        MethodInput(
            "dblp",
            "TNTRec + FHA",
            assignment_dir / "TNTRec-dblp-native-fha-m3-assignments.jsonl",
            "fha",
        ),
        MethodInput(
            "dblp",
            "PTF + FHA",
            assignment_dir
            / "PTF-dblp-native_candidate_filtered-fha-m3-assignments.jsonl",
            "fha",
        ),
        MethodInput(
            "uspto",
            "RarestFirst",
            assignment_dir
            / "RarestFirst-uspto-large_weight-implicit-assignments.jsonl",
            "rarest_skill",
        ),
        MethodInput(
            "uspto",
            "vBnn + FHA",
            assignment_dir
            / "vBnn-uspto-native_stored100-fha-m3-assignments.jsonl",
            "fha",
        ),
        MethodInput(
            "uspto",
            "TNTRec + FHA",
            assignment_dir / "TNTRec-uspto-native-fha-m3-assignments.jsonl",
            "fha",
        ),
    ]
    if include_taxaresp_dblp:
        inputs.append(
            MethodInput(
                "dblp",
                "TaxaResp (native)",
                ROOT
                / (
                    "outputs/stage2_training/"
                    "dblp_grounded_gpt5mini_openai1536_hierarchy_student_seed13_"
                    "test2019_xi070_topm20_maxweighted"
                ),
                "taxaresp",
            )
        )
    if include_taxaresp_uspto:
        inputs.append(
            MethodInput(
                "uspto",
                "TaxaResp (native)",
                ROOT
                / (
                    "outputs/stage2_training/"
                    "uspto_grounded_gpt5mini_openai1536_hierarchy_student_seed13_"
                    "formal_test_2019_fixed_threshold0p70_topm20_maxweighted"
                ),
                "taxaresp",
            )
        )
    for dataset, specs in (
        ("dblp", extra_taxaresp_dblp),
        ("uspto", extra_taxaresp_uspto),
    ):
        option = f"--taxaresp-{dataset}"
        for spec in specs:
            if "=" not in spec:
                raise ValueError(
                    f"{option} expects METHOD=OUTPUT_DIR, got {spec!r}"
                )
            method, directory = spec.split("=", 1)
            if not method.strip() or not directory.strip():
                raise ValueError(
                    f"{option} expects METHOD=OUTPUT_DIR, got {spec!r}"
                )
            inputs.append(
                MethodInput(
                    dataset,
                    method.strip(),
                    Path(directory.strip()),
                    "taxaresp",
                )
            )
    return inputs


def load_task_nodes(
    path: Path,
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    order: list[str] = []
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for row in read_jsonl(path):
        paper_id = str(row["paper_id"])
        if paper_id not in seen:
            seen.add(paper_id)
            order.append(paper_id)
        if bool(row.get("is_root")) or str(row.get("node_id")) == "__root__":
            continue
        by_paper[paper_id].append(row)
    if len(order) != 500:
        raise ValueError(f"Expected 500 task trees in {path}, got {len(order)}")
    return order, dict(by_paper)


def build_authority(
    paths: DatasetPaths,
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, Any],
]:
    history_ids = read_first_tsv_column(paths.history_ids_tsv)
    history_id_to_index = {
        history_id: index for index, history_id in enumerate(history_ids)
    }
    needed_node_ids = {
        str(node["node_id"])
        for nodes in task_nodes.values()
        for node in nodes
    }
    author_node_rows = load_author_node_history_weights_from_paper_fos(
        paths.history_author_papers_tsv,
        history_id_to_index,
        paths.history_paper_fos_weights_tsv,
        node_link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        taxonomy_edges=paths.taxonomy_edges,
        needed_node_ids=needed_node_ids,
    )
    history: dict[str, dict[str, float]] = {}
    node_max_log: dict[str, float] = defaultdict(float)
    for author_id, node_rows in author_node_rows.items():
        author_history: dict[str, float] = {}
        for node_id, rows in node_rows.items():
            total = float(sum(float(weight) for _, weight in rows))
            if total <= 0.0:
                continue
            author_history[node_id] = total
            node_max_log[node_id] = max(node_max_log[node_id], math.log1p(total))
        history[str(author_id)] = author_history

    authority: dict[str, dict[str, float]] = defaultdict(dict)
    for author_id, node_history in history.items():
        for node_id, value in node_history.items():
            denominator = node_max_log.get(node_id, 0.0)
            if denominator > 0.0:
                authority[node_id][author_id] = math.log1p(value) / denominator
    audit = {
        "dataset": paths.dataset,
        "node_link_mode": "minimal_tree",
        "node_weight_mode": "max_weighted",
        "candidate_experts_with_history": len(history),
        "needed_task_node_ids": len(needed_node_ids),
        "task_node_ids_with_nonzero_authority": len(authority),
        "task_node_ids_without_authority": sorted(needed_node_ids - set(authority)),
    }
    return dict(authority), audit


TOKEN = re.compile(r"[A-Za-z0-9]+")


def recover_skill_surface(skill: str, title: str) -> str:
    tokens = TOKEN.findall(title.lower())
    if not tokens:
        return skill

    def score(token: str) -> tuple[float, int, str]:
        prefix = 0
        for left, right in zip(skill.lower(), token):
            if left != right:
                break
            prefix += 1
        prefix_ratio = prefix / max(1, min(len(skill), len(token)))
        sequence_ratio = SequenceMatcher(None, skill.lower(), token).ratio()
        exactish = float(
            token.startswith(skill.lower()) or skill.lower().startswith(token)
        )
        return (2.0 * exactish + prefix_ratio + sequence_ratio, -len(token), token)

    best = max(tokens, key=score)
    return f"{skill} {best}" if best != skill else skill


def rarest_node_assignment(
    row: Mapping[str, Any],
    nodes: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, Any]]:
    skill_assignments = row.get("skill_assignments") or []
    skills = [str(item["skill"]) for item in skill_assignments]
    owner_by_skill = {
        str(item["skill"]): str(item["owner_id"])
        for item in skill_assignments
        if item.get("owner_id") is not None
    }
    if not skills:
        return {}, {
            "nodes": len(nodes),
            "skills": 0,
            "zero_similarity_nodes": len(nodes),
            "mean_selected_similarity": 0.0,
        }
    title = str(row.get("title") or "")
    if not title:
        title = " ".join(str(item.get("skill") or "") for item in skill_assignments)
    skill_texts = [recover_skill_surface(skill, title) for skill in skills]
    node_texts = [
        " ".join(
            [
                str(node.get("node_name") or ""),
                str(node.get("role_description") or ""),
            ]
        )
        for node in nodes
    ]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        lowercase=True,
        norm="l2",
        min_df=1,
    )
    matrix = vectorizer.fit_transform(skill_texts + node_texts)
    skill_matrix = matrix[: len(skills)]
    node_matrix = matrix[len(skills) :]
    similarities = (node_matrix @ skill_matrix.T).toarray()
    selected = np.argmax(similarities, axis=1)
    selected_scores = similarities[np.arange(len(nodes)), selected]
    node_to_owner = {
        str(node["node_id"]): owner_by_skill[skills[int(skill_index)]]
        for node, skill_index in zip(nodes, selected)
    }
    skill_use = Counter(skills[int(index)] for index in selected)
    return node_to_owner, {
        "nodes": len(nodes),
        "skills": len(skills),
        "skill_texts": skill_texts,
        "zero_similarity_nodes": int(np.count_nonzero(selected_scores <= 0.0)),
        "mean_selected_similarity": float(np.mean(selected_scores)),
        "min_selected_similarity": float(np.min(selected_scores)),
        "max_selected_similarity": float(np.max(selected_scores)),
        "skill_node_counts": dict(skill_use),
    }


def load_fha_assignments(
    path: Path,
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, tuple[list[str], dict[str, str]]], dict[str, Any]]:
    output: dict[str, tuple[list[str], dict[str, str]]] = {}
    status_counts: Counter[str] = Counter()
    for row in read_jsonl(path):
        paper_id = str(row["paper_id"])
        roster = dedupe(row.get("predicted_team_ids") or [])
        status = str(row.get("status") or "")
        status_counts[status] += 1
        node_to_owner = {
            str(item["node_id"]): str(item["owner_id"])
            for item in row.get("node_assignments") or []
        }
        expected = {str(node["node_id"]) for node in task_nodes[paper_id]}
        if status == "success" and set(node_to_owner) != expected:
            raise ValueError(
                f"{path}:{paper_id} assignment nodes do not cover the task tree"
            )
        output[paper_id] = (roster, node_to_owner)
    return output, {"status_counts": dict(sorted(status_counts.items()))}


def load_rarest_assignments(
    path: Path,
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, tuple[list[str], dict[str, str]]], dict[str, Any]]:
    output: dict[str, tuple[list[str], dict[str, str]]] = {}
    audits = []
    rows = read_jsonl(path)
    title_by_paper: dict[str, str] = {}
    if rows and rows[0].get("source_prediction_file"):
        source_path = Path(str(rows[0]["source_prediction_file"]))
        title_by_paper = {
            str(source_row["paper_id"]): str(source_row.get("title") or "")
            for source_row in read_jsonl(source_path)
            if str(source_row.get("graph_setting")) == "large_weight"
        }
    for row in rows:
        paper_id = str(row["paper_id"])
        nodes = task_nodes[paper_id]
        roster = dedupe(row.get("predicted_team_ids") or [])
        bridged_row = dict(row)
        bridged_row["title"] = title_by_paper.get(paper_id, "")
        node_to_owner, audit = rarest_node_assignment(bridged_row, nodes)
        if set(node_to_owner) != {str(node["node_id"]) for node in nodes}:
            raise ValueError(f"RarestFirst bridge failed for {paper_id}")
        if any(owner not in roster for owner in node_to_owner.values()):
            raise ValueError(f"RarestFirst bridge owner outside roster for {paper_id}")
        audit["paper_id"] = paper_id
        audits.append(audit)
        output[paper_id] = (roster, node_to_owner)
    return output, {
        "bridge": (
            "Within-task character TF-IDF (2-5 grams) maps every non-root task "
            "node to a required skill; the node inherits that skill's native provider."
        ),
        "tasks": len(audits),
        "zero_similarity_nodes": sum(
            int(row["zero_similarity_nodes"]) for row in audits
        ),
        "total_nodes": sum(int(row["nodes"]) for row in audits),
        "mean_selected_similarity": float(
            np.mean([float(row["mean_selected_similarity"]) for row in audits])
        ),
        "per_task": audits,
    }


def load_taxaresp_assignments(
    directory: Path,
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, tuple[list[str], dict[str, str]]], dict[str, Any]]:
    predictions = {
        str(row["paper_id"]): dedupe(row.get("predictions") or [])
        for row in read_jsonl(directory / "native_size_predictions.jsonl")
    }
    node_to_owner: dict[str, dict[str, str]] = defaultdict(dict)
    virtual_root_owner: dict[str, str] = {}
    with (directory / "region_assignments.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            paper_id = str(row["paper_id"])
            owner = str(row["assigned_author_id"])
            for node_id in str(row["node_ids"]).split(","):
                if node_id == "__root__":
                    previous = virtual_root_owner.setdefault(paper_id, owner)
                    if previous != owner:
                        raise ValueError(
                            f"Multiple TaxaResp root owners for {paper_id}"
                        )
                elif node_id:
                    node_to_owner[paper_id][node_id] = owner
    raw_regions = directory / "raw_region_assignments.tsv"
    if raw_regions.exists():
        with raw_regions.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                region_nodes = {
                    node_id
                    for node_id in str(row["node_ids"]).split(",")
                    if node_id
                }
                if "__root__" not in region_nodes:
                    continue
                paper_id = str(row["paper_id"])
                owner = str(row["assigned_author_id"])
                previous = virtual_root_owner.setdefault(paper_id, owner)
                if previous != owner:
                    raise ValueError(f"Multiple TaxaResp root owners for {paper_id}")
                for node_id in region_nodes - {"__root__"}:
                    if node_to_owner[paper_id].get(node_id) != owner:
                        raise ValueError(
                            f"TaxaResp root-region owner mismatch for {paper_id}:{node_id}"
                        )
    output = {}
    for paper_id, roster in predictions.items():
        expected = {str(node["node_id"]) for node in task_nodes[paper_id]}
        if set(node_to_owner[paper_id]) != expected:
            raise ValueError(f"TaxaResp regions do not cover {paper_id}")
        if not set(node_to_owner[paper_id].values()) <= set(roster):
            raise ValueError(f"TaxaResp node owner outside roster for {paper_id}")
        output[paper_id] = (roster, dict(node_to_owner[paper_id]))
    return output, {
        "source_directory": str(directory),
        "virtual_root_source": str(
            raw_regions
            if raw_regions.exists()
            else directory / "region_assignments.tsv"
        ),
        "virtual_root_owner_by_paper": virtual_root_owner,
    }


def path_to_root(
    node_id: str,
    parent_by_node: Mapping[str, str],
) -> list[str]:
    path = [node_id]
    seen = {node_id}
    while path[-1] != "__root__":
        parent = parent_by_node.get(path[-1])
        if parent is None:
            raise ValueError(f"Task-tree node lacks a root path: {node_id}")
        if parent in seen:
            raise ValueError(f"Cycle in task tree at {parent}")
        path.append(parent)
        seen.add(parent)
    return path


def closure_size(
    assigned_nodes: Sequence[str],
    parent_by_node: Mapping[str, str],
) -> int:
    if not assigned_nodes:
        return 0
    paths = [path_to_root(node_id, parent_by_node) for node_id in assigned_nodes]
    common = set(paths[0])
    for path in paths[1:]:
        common &= set(path)
    if not common:
        raise ValueError("No common task-tree ancestor")
    depth_from_root = {
        node_id: len(path_to_root(node_id, parent_by_node))
        for node_id in common
    }
    lca = max(common, key=lambda node_id: depth_from_root[node_id])
    closure: set[str] = set()
    for path in paths:
        for node_id in path:
            closure.add(node_id)
            if node_id == lca:
                break
    return len(closure)


def responsibility_connectivity(
    assigned_by_expert: Mapping[str, Sequence[str]],
    parent_by_node: Mapping[str, str],
    *,
    virtual_root_owner: str | None = None,
    virtual_root_id: str = "__root__",
) -> float:
    """Return the share of active experts with a connected responsibility.

    The virtual root participates only in the responsibility of the expert
    that actually owns the predicted root-containing region.  Empty
    assignments do not define active experts and are excluded from the
    denominator.
    """
    active_assignments = [
        (str(expert_id), list(dict.fromkeys(map(str, assigned))))
        for expert_id, assigned in assigned_by_expert.items()
        if assigned
    ]
    if not active_assignments:
        return 0.0

    connected = 0
    for expert_id, assigned in active_assignments:
        evaluated = assigned
        if expert_id == virtual_root_owner and virtual_root_id not in assigned:
            root_augmented = [*assigned, virtual_root_id]
            evaluated = root_augmented
        if closure_size(evaluated, parent_by_node) == len(evaluated):
            connected += 1
    return connected / len(active_assignments)


def mean_pairwise_js(profiles: np.ndarray) -> float:
    team_size = int(profiles.shape[0])
    if team_size < 2:
        return 0.0
    total = 0.0
    pair_count = 0
    for left in range(team_size - 1):
        p = profiles[left]
        q = profiles[left + 1 :]
        midpoint = 0.5 * (q + p[None, :])
        js = 0.5 * (
            np.sum(p[None, :] * np.log2(p[None, :] / midpoint), axis=1)
            + np.sum(q * np.log2(q / midpoint), axis=1)
        )
        total += float(np.sum(js))
        pair_count += len(js)
    return total / pair_count


def task_metrics(
    nodes: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    node_to_owner: Mapping[str, str],
    authority: Mapping[str, Mapping[str, float]],
    virtual_root_owner: str | None = None,
) -> dict[str, float]:
    node_ids = [str(node["node_id"]) for node in nodes]
    weights = np.asarray(
        [float(node.get("node_weight") or 1.0) for node in nodes],
        dtype=np.float64,
    )
    total_weight = float(np.sum(weights))
    team = dedupe(roster)
    team_size = len(team)
    if team_size == 0:
        return {
            "functional_coverage": 0.0,
            "owner_fit": 0.0,
            "expertise_diversity": 0.0,
            "responsibility_connectivity": 0.0,
            "responsibility_compactness": 0.0,
            "load_cv": 0.0,
            "load_imbalance": 0.0,
        }
    expert_index = {expert_id: index for index, expert_id in enumerate(team)}
    auth_matrix = np.zeros((team_size, len(node_ids)), dtype=np.float64)
    for node_index, node_id in enumerate(node_ids):
        node_authority = authority.get(node_id, {})
        for expert_id, row_index in expert_index.items():
            auth_matrix[row_index, node_index] = float(
                node_authority.get(expert_id, 0.0)
            )

    functional_coverage = float(
        np.sum(weights * np.max(auth_matrix, axis=0)) / total_weight
    )
    owner_authority = np.zeros(len(node_ids), dtype=np.float64)
    assigned_by_expert: dict[str, list[str]] = {
        expert_id: [] for expert_id in team
    }
    for node_index, node_id in enumerate(node_ids):
        owner = node_to_owner.get(node_id)
        if owner is None:
            continue
        if owner not in expert_index:
            raise ValueError(f"Node owner {owner} is outside the evaluated roster")
        owner_authority[node_index] = auth_matrix[expert_index[owner], node_index]
        assigned_by_expert[owner].append(node_id)
    owner_fit = float(np.sum(weights * owner_authority) / total_weight)
    if owner_fit > functional_coverage + 1e-12:
        raise ValueError("OwnerFit exceeds FuncCov")

    epsilon = 1e-12
    unnormalized = weights[None, :] * (auth_matrix + epsilon)
    profiles = unnormalized / np.sum(unnormalized, axis=1, keepdims=True)
    expertise_diversity = mean_pairwise_js(profiles)

    parent_by_node = {}
    for node in nodes:
        parents = [str(value) for value in node.get("tree_parent_node_ids") or []]
        if len(parents) != 1:
            raise ValueError(f"Expected one task-tree parent for {node['id']}")
        parent_by_node[str(node["node_id"])] = parents[0]
    compactness_values = []
    node_weight = dict(zip(node_ids, weights.tolist()))
    loads = []
    for expert_id in team:
        assigned = assigned_by_expert[expert_id]
        if assigned:
            compactness_values.append(
                len(assigned) / closure_size(assigned, parent_by_node)
            )
        else:
            compactness_values.append(0.0)
        loads.append(sum(node_weight[node_id] for node_id in assigned))
    if virtual_root_owner is None:
        virtual_root_owner = node_to_owner.get("__root__")
    resp_connectivity = responsibility_connectivity(
        assigned_by_expert,
        parent_by_node,
        virtual_root_owner=virtual_root_owner,
    )
    responsibility_compactness = float(np.mean(compactness_values))
    if team_size == 1:
        load_cv = 0.0
        load_imbalance = 0.0
    else:
        load_array = np.asarray(loads, dtype=np.float64)
        load_cv = float(np.std(load_array, ddof=0) / np.mean(load_array))
        load_imbalance = min(
            1.0,
            max(0.0, load_cv / math.sqrt(team_size - 1)),
        )
    return {
        "functional_coverage": functional_coverage,
        "owner_fit": owner_fit,
        "expertise_diversity": expertise_diversity,
        "responsibility_connectivity": resp_connectivity,
        "responsibility_compactness": responsibility_compactness,
        "load_cv": load_cv,
        "load_imbalance": load_imbalance,
    }


def evaluate_method(
    method: MethodInput,
    order: Sequence[str],
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
    authority: Mapping[str, Mapping[str, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if method.format == "fha":
        assignments, assignment_audit = load_fha_assignments(
            method.assignment_path, task_nodes
        )
    elif method.format == "rarest_skill":
        assignments, assignment_audit = load_rarest_assignments(
            method.assignment_path, task_nodes
        )
    elif method.format == "taxaresp":
        assignments, assignment_audit = load_taxaresp_assignments(
            method.assignment_path, task_nodes
        )
    else:
        raise ValueError(f"Unknown assignment format: {method.format}")
    virtual_root_owner_by_paper = assignment_audit.get(
        "virtual_root_owner_by_paper",
        {},
    )
    totals: Counter[str] = Counter()
    per_task = []
    for paper_id in order:
        roster, node_to_owner = assignments.get(paper_id, ([], {}))
        metrics = task_metrics(
            task_nodes[paper_id],
            roster,
            node_to_owner,
            authority,
            virtual_root_owner=virtual_root_owner_by_paper.get(paper_id),
        )
        for key, value in metrics.items():
            totals[key] += value
        per_task.append(
            {
                "dataset": method.dataset,
                "method": method.method,
                "paper_id": paper_id,
                "team_size": len(roster),
                "node_count": len(task_nodes[paper_id]),
                **metrics,
            }
        )
    summary = {
        "dataset": method.dataset,
        "method": method.method,
        "tasks": len(order),
        "assignment_source": str(method.assignment_path),
        **{key: float(value / len(order)) for key, value in totals.items()},
    }
    return summary, per_task, assignment_audit


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=list(rows[0].keys()),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths_by_dataset = dataset_paths()
    inputs = method_inputs(
        args.assignment_dir,
        args.include_taxaresp_dblp,
        args.include_taxaresp_uspto,
        args.taxaresp_dblp,
        args.taxaresp_uspto,
        args.only_taxaresp,
    )
    if not inputs:
        raise SystemExit(
            "No assignment inputs selected; pass --taxaresp-dblp, "
            "--taxaresp-uspto, or remove --only-taxaresp"
        )
    summaries = []
    all_per_task = []
    audits: dict[str, Any] = {}
    for dataset in ("dblp", "uspto"):
        dataset_inputs = [item for item in inputs if item.dataset == dataset]
        if not dataset_inputs:
            continue
        paths = paths_by_dataset[dataset]
        order, task_nodes = load_task_nodes(paths.role_records_jsonl)
        authority, authority_audit = build_authority(paths, task_nodes)
        audits[f"{dataset}:authority"] = authority_audit
        for method in dataset_inputs:
            summary, per_task, assignment_audit = evaluate_method(
                method,
                order,
                task_nodes,
                authority,
            )
            summaries.append(summary)
            all_per_task.extend(per_task)
            audits[f"{dataset}:{method.method}:assignment"] = assignment_audit
            print(
                f"{dataset} {method.method}: "
                f"FuncCov={summary['functional_coverage']:.6f} "
                f"OwnerFit={summary['owner_fit']:.6f} "
                f"ExpertiseDiv={summary['expertise_diversity']:.6f} "
                f"RespConn={summary['responsibility_connectivity']:.6f} "
                f"RespComp={summary['responsibility_compactness']:.6f} "
                f"LoadCV={summary['load_cv']:.6f} "
                f"LoadImb={summary['load_imbalance']:.6f}"
            )
    write_tsv(args.out_dir / "structured_quality_summary.tsv", summaries)
    write_tsv(args.out_dir / "structured_quality_per_task.tsv", all_per_task)
    run_config = {
        "metric_protocol": {
            "task_nodes": "all non-root nodes",
            "history_node_link_mode": "minimal_tree",
            "history_node_weight_mode": "max_weighted",
            "authority": (
                "log1p historical node evidence divided by the maximum log1p "
                "evidence over the formal candidate pool at that node"
            ),
            "macro_averaging": "compute each metric per task, then average over 500 tasks",
            "empty_roster_policy": "all metrics are zero",
            "responsibility_connectivity": (
                "fraction of active experts whose full predicted responsibility "
                "is connected; the virtual root is retained only for its actual "
                "predicted owner"
            ),
            "responsibility_compactness": (
                "legacy diagnostic: assigned-node count divided by connecting-"
                "closure size, averaged over the full roster"
            ),
            "zero_load_members": "retained in RespComp and LoadImb; excluded from RespConn",
            "load_imbalance": (
                "population load CV divided by sqrt(team_size - 1); "
                "defined as zero for a single-member team"
            ),
            "load_cv": (
                "population coefficient of variation over node-weight loads "
                "of the deduplicated predicted roster"
            ),
            "rarest_skill_bridge": (
                "within-task character TF-IDF (2-5 grams), task node to required "
                "skill, then inherit the method-native skill provider"
            ),
        },
        "summaries": summaries,
        "audits": audits,
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
