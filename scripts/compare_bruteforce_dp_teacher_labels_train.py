#!/usr/bin/env python3
"""Compare brute-force and exact DP teacher cuts on Stage-1 train samples."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import (  # noqa: E402
    GPT5_MINI_MIN_TREE_TRAIN,
    REGION_SCORE_MODES,
    file_sha256,
    paths_from_args,
    region_expert_score,
    task_node_expert_scores,
    teacher_labels_bruteforce,
    tree_nodes_and_edges,
)
from scripts.evaluate_stage1_trained_topm_union import load_model  # noqa: E402
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_train_paths  # noqa: E402
from src.stage1_smoke_training import Stage1Task, load_fos_name_to_id, load_tasks  # noqa: E402


@dataclass(frozen=True)
class ClosedRegion:
    node_ids: frozenset[str]
    expert_idx: int
    score: float


@dataclass(frozen=True)
class DPState:
    open_nodes: frozenset[str]
    used_mask: int
    closed_score: float
    closed_regions: tuple[ClosedRegion, ...]
    cut_edges: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class DPResult:
    best_j: float
    cut_edges: frozenset[tuple[str, str]]
    regions: tuple[ClosedRegion, ...]
    labels: dict[tuple[str, str], int]
    state_count_total: int
    state_count_max_node: int
    root_state_count: int


@dataclass(frozen=True)
class OwnerDPState:
    """Exact DP state with the owner of the open root region fixed."""

    open_owner_idx: int
    open_node_mask: int
    open_score_sum: float
    open_valid_count: int
    closed_mask: int
    closed_score: float
    closed_regions: tuple[tuple[int, int, float], ...]
    cut_edge_mask: int


@dataclass
class OwnerDPFrontier:
    """Discrete upper envelope of open-region score lines for one DP key."""

    states: list[OwnerDPState]
    best_utilities: np.ndarray
    winners: list[OwnerDPState]


def parse_args() -> argparse.Namespace:
    defaults = canonical_train_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_TRAIN / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embeddings.npy"))
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument("--history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--stage1-checkpoint", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="unweighted",
    )
    parser.add_argument("--max-papers", type=int, default=50)
    parser.add_argument(
        "--out-dir",
        default="outputs/bruteforce_teacher_labels/minimal_tree_train_50_gpt5mini_untrained_dp_compare",
    )
    parser.add_argument("--j-tol", type=float, default=1e-8)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_role_rows_by_paper(path: Path) -> dict[str, list[dict]]:
    rows_by_paper: dict[str, list[dict]] = {}
    for row in iter_jsonl(path):
        paper_id = str(row.get("paper_id") or "")
        if paper_id:
            rows_by_paper.setdefault(paper_id, []).append(row)
    return rows_by_paper


def bit_count(value: int) -> int:
    return int(value.bit_count())


def update_best_state(
    states: dict[tuple[frozenset[str], int], DPState],
    candidate: DPState,
) -> None:
    key = (candidate.open_nodes, candidate.used_mask)
    current = states.get(key)
    if current is None or candidate.closed_score > current.closed_score:
        states[key] = candidate


def exact_dp_teacher_labels(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    team: Sequence[str],
    scores: Mapping[tuple[str, str], float],
    root_node: str = "__root__",
) -> DPResult:
    """Exact tree DP for the same objective as brute-force enumeration.

    State meaning: a subtree partition with one open connected region
    containing the subtree root, plus zero or more closed regions already
    assigned to distinct experts. When a child edge is cut, the child's open
    region is closed and assigned immediately.
    """

    k = len(team)
    children: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    edge_set = set(edges)
    for parent, child in edges:
        children.setdefault(parent, []).append(child)
        children.setdefault(child, [])

    if root_node not in children:
        root_node = nodes[0]

    stats = {"total": 0, "max_node": 0, "root": 0}
    region_score_cache: dict[tuple[frozenset[str], int], float] = {}

    def cached_region_score(region_nodes: frozenset[str], expert_idx: int) -> float:
        key = (region_nodes, expert_idx)
        cached = region_score_cache.get(key)
        if cached is not None:
            return cached
        score = region_expert_score(region_nodes, team[expert_idx], scores)
        region_score_cache[key] = score
        return score

    def solve(node_id: str) -> dict[tuple[frozenset[str], int], DPState]:
        states: dict[tuple[frozenset[str], int], DPState] = {
            (frozenset([node_id]), 0): DPState(
                open_nodes=frozenset([node_id]),
                used_mask=0,
                closed_score=0.0,
                closed_regions=(),
                cut_edges=frozenset(),
            )
        }
        for child_id in children.get(node_id, []):
            child_states = solve(child_id)
            next_states: dict[tuple[frozenset[str], int], DPState] = {}
            for parent_state in states.values():
                for child_state in child_states.values():
                    if parent_state.used_mask & child_state.used_mask:
                        continue
                    merged_used = parent_state.used_mask | child_state.used_mask
                    if bit_count(merged_used) > k - 1:
                        continue
                    merged_score = parent_state.closed_score + child_state.closed_score
                    merged_regions = parent_state.closed_regions + child_state.closed_regions
                    merged_cuts = parent_state.cut_edges | child_state.cut_edges

                    kept = DPState(
                        open_nodes=parent_state.open_nodes | child_state.open_nodes,
                        used_mask=merged_used,
                        closed_score=merged_score,
                        closed_regions=merged_regions,
                        cut_edges=merged_cuts,
                    )
                    update_best_state(next_states, kept)

                    for expert_idx, expert_id in enumerate(team):
                        bit = 1 << expert_idx
                        if merged_used & bit:
                            continue
                        closed_used = merged_used | bit
                        if bit_count(closed_used) > k - 1:
                            continue
                        region_score = cached_region_score(child_state.open_nodes, expert_idx)
                        if region_score == -math.inf:
                            continue
                        cut = DPState(
                            open_nodes=parent_state.open_nodes,
                            used_mask=closed_used,
                            closed_score=merged_score + region_score,
                            closed_regions=merged_regions
                            + (
                                ClosedRegion(
                                    node_ids=child_state.open_nodes,
                                    expert_idx=expert_idx,
                                    score=region_score,
                                ),
                            ),
                            cut_edges=merged_cuts | frozenset([(node_id, child_id)]),
                        )
                        update_best_state(next_states, cut)
            states = next_states

        stats["total"] += len(states)
        stats["max_node"] = max(stats["max_node"], len(states))
        if node_id == root_node:
            stats["root"] = len(states)
        return states

    best_j = -math.inf
    best_regions: tuple[ClosedRegion, ...] = ()
    best_cut_edges: frozenset[tuple[str, str]] = frozenset()
    full_mask = (1 << k) - 1

    for state in solve(root_node).values():
        if bit_count(state.used_mask) != k - 1:
            continue
        remaining_mask = full_mask ^ state.used_mask
        if remaining_mask == 0 or remaining_mask & (remaining_mask - 1):
            continue
        expert_idx = remaining_mask.bit_length() - 1
        root_score = cached_region_score(state.open_nodes, expert_idx)
        if root_score == -math.inf:
            continue
        total = state.closed_score + root_score
        if total > best_j:
            best_j = total
            best_cut_edges = state.cut_edges
            best_regions = state.closed_regions + (
                ClosedRegion(node_ids=state.open_nodes, expert_idx=expert_idx, score=root_score),
            )

    labels = {edge: int(edge in best_cut_edges or (edge[1], edge[0]) in best_cut_edges) for edge in edge_set}
    return DPResult(
        best_j=best_j,
        cut_edges=best_cut_edges,
        regions=best_regions,
        labels=labels,
        state_count_total=stats["total"],
        state_count_max_node=stats["max_node"],
        root_state_count=stats["root"],
    )


def exact_owner_dp_teacher_labels(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    team: Sequence[str],
    scores: Mapping[tuple[str, str], float],
    root_node: str = "__root__",
    region_score_mode: str = "mean_valid",
) -> DPResult:
    """Exact owner-labelled tree DP with Pareto pruning.

    The open region containing a subtree root has a fixed owner. For states
    with identical owner, current denominator, valid-score count, and
    closed-owner mask, a state is removable only when another state is no
    worse for every possible future denominator. ``mean_valid`` uses the
    valid-score count as the denominator; ``mean_all`` uses the full region
    node count while still requiring at least one valid node/expert score.
    """

    if region_score_mode not in REGION_SCORE_MODES:
        raise ValueError(f"unsupported region score mode: {region_score_mode}")
    k = len(team)
    node_to_bit = {node_id: 1 << idx for idx, node_id in enumerate(nodes)}
    edge_order = list(edges)
    edge_to_bit = {edge: 1 << idx for idx, edge in enumerate(edge_order)}
    children: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    for parent, child in edges:
        children.setdefault(parent, []).append(child)
        children.setdefault(child, [])
    if root_node not in children:
        root_node = nodes[0]

    stats = {"total": 0, "max_node": 0, "root": 0}
    max_future_count = len(nodes)
    full_expert_mask = (1 << k) - 1
    support_node_mask = sum(
        node_to_bit[node_id]
        for node_id in nodes
        if any((node_id, expert_id) in scores for expert_id in team)
    )
    exactly_one_support_node_per_region = (
        bit_count(support_node_mask) == k
    )
    reciprocal_denominator_cache: dict[tuple[int, int], np.ndarray] = {}

    def open_denominator(state: OwnerDPState) -> int:
        if region_score_mode == "mean_valid":
            return state.open_valid_count
        return bit_count(state.open_node_mask)

    def add_pareto(
        states: dict[tuple[int, int, int, int], OwnerDPFrontier],
        candidate: OwnerDPState,
        max_additional_nodes: int,
    ) -> None:
        if (
            exactly_one_support_node_per_region
            and candidate.open_valid_count == 0
            and bit_count(
                candidate.open_node_mask & support_node_mask
            )
            == 1
        ):
            return
        key = (
            candidate.open_owner_idx,
            open_denominator(candidate),
            (
                candidate.open_valid_count
                if region_score_mode == "mean_valid"
                else int(candidate.open_valid_count > 0)
            ),
            candidate.closed_mask,
        )
        base_denominator = open_denominator(candidate)
        denominator_key = (base_denominator, max_additional_nodes)
        reciprocal_denominators = reciprocal_denominator_cache.get(
            denominator_key
        )
        if reciprocal_denominators is None:
            future_start = 1 if base_denominator == 0 else 0
            if future_start > max_additional_nodes:
                return
            reciprocal_denominators = 1.0 / (
                base_denominator
                + np.arange(
                    future_start,
                    max_additional_nodes + 1,
                    dtype=np.float64,
                )
            )
            reciprocal_denominator_cache[denominator_key] = (
                reciprocal_denominators
            )

        candidate_utilities = (
            candidate.closed_score
            + candidate.open_score_sum * reciprocal_denominators
        )
        frontier = states.get(key)
        if frontier is None:
            states[key] = OwnerDPFrontier(
                states=[candidate],
                best_utilities=candidate_utilities,
                winners=[candidate] * len(candidate_utilities),
            )
            return

        for state in frontier.states:
            if (
                state.closed_score >= candidate.closed_score
                and state.open_score_sum >= candidate.open_score_sum
            ):
                return

        improved = candidate_utilities > frontier.best_utilities
        if not bool(np.any(improved)):
            return
        winners = list(frontier.winners)
        for winner_idx in np.flatnonzero(improved):
            winners[int(winner_idx)] = candidate
        winner_ids = {id(state) for state in winners}
        relevant_states = [
            state for state in frontier.states if id(state) in winner_ids
        ]
        relevant_states.append(candidate)
        states[key] = OwnerDPFrontier(
            states=relevant_states,
            best_utilities=np.maximum(
                frontier.best_utilities,
                candidate_utilities,
            ),
            winners=winners,
        )

    def solve(
        node_id: str,
    ) -> tuple[dict[tuple[int, int, int, int], OwnerDPFrontier], int]:
        states: dict[tuple[int, int, int, int], OwnerDPFrontier] = {}
        for expert_idx, expert_id in enumerate(team):
            node_score = scores.get((node_id, expert_id))
            add_pareto(
                states,
                OwnerDPState(
                    open_owner_idx=expert_idx,
                    open_node_mask=node_to_bit[node_id],
                    open_score_sum=0.0 if node_score is None else float(node_score),
                    open_valid_count=0 if node_score is None else 1,
                    closed_mask=0,
                    closed_score=0.0,
                    closed_regions=(),
                    cut_edge_mask=0,
                ),
                max_future_count - 1,
            )

        processed_node_count = 1
        for child_id in children.get(node_id, []):
            child_states, child_node_count = solve(child_id)
            merged_processed_node_count = processed_node_count + child_node_count
            max_additional_nodes = max_future_count - merged_processed_node_count
            next_states: dict[
                tuple[int, int, int, int],
                OwnerDPFrontier,
            ] = {}
            parent_values = [
                state
                for frontier in states.values()
                for state in frontier.states
            ]
            child_values = [
                state
                for frontier in child_states.values()
                for state in frontier.states
            ]
            child_by_owner: list[list[OwnerDPState]] = [[] for _ in range(k)]
            child_by_used_mask: dict[int, list[OwnerDPState]] = {}
            for child_state in child_values:
                child_by_owner[child_state.open_owner_idx].append(child_state)
                child_used = child_state.closed_mask | (1 << child_state.open_owner_idx)
                child_by_used_mask.setdefault(child_used, []).append(child_state)
            compatible_child_masks_cache: dict[int, tuple[int, ...]] = {}
            compatible_keep_states_cache: dict[
                tuple[int, int],
                tuple[OwnerDPState, ...],
            ] = {}

            for parent_state in parent_values:
                parent_used = parent_state.closed_mask | (1 << parent_state.open_owner_idx)
                owner_bit = 1 << parent_state.open_owner_idx
                keep_cache_key = (
                    parent_state.open_owner_idx,
                    parent_state.closed_mask,
                )
                compatible_keep_states = compatible_keep_states_cache.get(
                    keep_cache_key
                )
                if compatible_keep_states is None:
                    compatible_keep_states = tuple(
                        child_state
                        for child_state in child_by_owner[
                            parent_state.open_owner_idx
                        ]
                        if not (
                            parent_state.closed_mask & child_state.closed_mask
                        )
                        and not (
                            (
                                parent_state.closed_mask
                                | child_state.closed_mask
                            )
                            & owner_bit
                        )
                    )
                    compatible_keep_states_cache[keep_cache_key] = (
                        compatible_keep_states
                    )
                for child_state in compatible_keep_states:
                    merged_open_node_mask = (
                        parent_state.open_node_mask
                        | child_state.open_node_mask
                    )
                    if (
                        exactly_one_support_node_per_region
                        and bit_count(
                            merged_open_node_mask & support_node_mask
                        )
                        > 1
                    ):
                        continue
                    add_pareto(
                        next_states,
                        OwnerDPState(
                            open_owner_idx=parent_state.open_owner_idx,
                            open_node_mask=merged_open_node_mask,
                            open_score_sum=parent_state.open_score_sum + child_state.open_score_sum,
                            open_valid_count=(
                                parent_state.open_valid_count + child_state.open_valid_count
                            ),
                            closed_mask=parent_state.closed_mask | child_state.closed_mask,
                            closed_score=parent_state.closed_score + child_state.closed_score,
                            closed_regions=(
                                parent_state.closed_regions + child_state.closed_regions
                            ),
                            cut_edge_mask=(
                                parent_state.cut_edge_mask
                                | child_state.cut_edge_mask
                            ),
                        ),
                        max_additional_nodes,
                    )

                compatible_child_masks = compatible_child_masks_cache.get(parent_used)
                if compatible_child_masks is None:
                    available_mask = full_expert_mask ^ parent_used
                    if (1 << bit_count(available_mask)) <= len(child_by_used_mask):
                        compatible_masks: list[int] = []
                        child_used_mask = available_mask
                        while child_used_mask:
                            if child_used_mask in child_by_used_mask:
                                compatible_masks.append(child_used_mask)
                            child_used_mask = (child_used_mask - 1) & available_mask
                    else:
                        compatible_masks = [
                            child_used_mask
                            for child_used_mask in child_by_used_mask
                            if not (child_used_mask & parent_used)
                        ]
                    compatible_child_masks = tuple(compatible_masks)
                    compatible_child_masks_cache[parent_used] = compatible_child_masks
                for child_used_mask in compatible_child_masks:
                    for child_state in child_by_used_mask.get(child_used_mask, ()):
                        if child_state.open_valid_count == 0:
                            continue
                        if (
                            exactly_one_support_node_per_region
                            and bit_count(
                                child_state.open_node_mask
                                & support_node_mask
                            )
                            != 1
                        ):
                            continue
                        child_region_score = (
                            child_state.open_score_sum / open_denominator(child_state)
                        )
                        add_pareto(
                            next_states,
                            OwnerDPState(
                                open_owner_idx=parent_state.open_owner_idx,
                                open_node_mask=parent_state.open_node_mask,
                                open_score_sum=parent_state.open_score_sum,
                                open_valid_count=parent_state.open_valid_count,
                                closed_mask=(
                                    parent_state.closed_mask
                                    | child_state.closed_mask
                                    | (1 << child_state.open_owner_idx)
                                ),
                                closed_score=(
                                    parent_state.closed_score
                                    + child_state.closed_score
                                    + child_region_score
                                ),
                                closed_regions=(
                                    parent_state.closed_regions
                                    + child_state.closed_regions
                                    + (
                                        (
                                            child_state.open_node_mask,
                                            child_state.open_owner_idx,
                                            child_region_score,
                                        ),
                                    )
                                ),
                                cut_edge_mask=(
                                    parent_state.cut_edge_mask
                                    | child_state.cut_edge_mask
                                    | edge_to_bit[(node_id, child_id)]
                                ),
                            ),
                            max_additional_nodes,
                        )
            processed_node_count = merged_processed_node_count
            remaining_node_capacity = len(nodes) - processed_node_count
            states = {}
            for frontier in next_states.values():
                for state in frontier.states:
                    if (
                        k
                        - bit_count(
                            state.closed_mask | (1 << state.open_owner_idx)
                        )
                        <= remaining_node_capacity
                    ):
                        add_pareto(
                            states,
                            state,
                            max_additional_nodes,
                        )

        state_count = sum(
            len(frontier.states) for frontier in states.values()
        )
        stats["total"] += state_count
        stats["max_node"] = max(stats["max_node"], state_count)
        if node_id == root_node:
            stats["root"] = state_count
        return states, processed_node_count

    best_j = -math.inf
    best_state: OwnerDPState | None = None
    full_mask = full_expert_mask
    root_states, _ = solve(root_node)
    for frontier in root_states.values():
        for state in frontier.states:
            if state.closed_mask | (1 << state.open_owner_idx) != full_mask:
                continue
            if state.open_valid_count == 0:
                continue
            if (
                exactly_one_support_node_per_region
                and bit_count(
                    state.open_node_mask & support_node_mask
                )
                != 1
            ):
                continue
            total = state.closed_score + state.open_score_sum / open_denominator(state)
            if total > best_j:
                best_j = total
                best_state = state

    if best_state is None:
        best_regions: tuple[ClosedRegion, ...] = ()
        best_cut_edges: frozenset[tuple[str, str]] = frozenset()
    else:
        root_region_score = best_state.open_score_sum / open_denominator(best_state)
        encoded_regions = best_state.closed_regions + (
            (
                best_state.open_node_mask,
                best_state.open_owner_idx,
                root_region_score,
            ),
        )
        best_regions = tuple(
            ClosedRegion(
                node_ids=frozenset(
                    node_id
                    for node_id, node_bit in node_to_bit.items()
                    if node_mask & node_bit
                ),
                expert_idx=expert_idx,
                score=region_score,
            )
            for node_mask, expert_idx, region_score in encoded_regions
        )
        best_cut_edges = frozenset(
            edge
            for edge, edge_bit in edge_to_bit.items()
            if best_state.cut_edge_mask & edge_bit
        )
    labels = {
        edge: int(edge in best_cut_edges or (edge[1], edge[0]) in best_cut_edges)
        for edge in edge_order
    }
    return DPResult(
        best_j=best_j,
        cut_edges=best_cut_edges,
        regions=best_regions,
        labels=labels,
        state_count_total=stats["total"],
        state_count_max_node=stats["max_node"],
        root_state_count=stats["root"],
    )


def format_edges(cuts: Sequence[tuple[str, str]], row_by_node: Mapping[str, dict]) -> str:
    parts: list[str] = []
    for parent, child in sorted(cuts):
        parent_name = row_by_node.get(parent, {}).get("node_name", parent)
        child_name = row_by_node.get(child, {}).get("node_name", child)
        parts.append(f"{parent_name}({parent})->{child_name}({child})")
    return " ; ".join(parts)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_from_args(args)
    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    tasks = load_tasks(paths.sample_jsonl, paths.role_descriptions_jsonl, name_to_fos_id, max_papers=args.max_papers)
    role_rows_by_paper = load_role_rows_by_paper(paths.role_descriptions_jsonl)
    resolver = MinimalTreeResolver(load_child_to_parents(Path(args.taxonomy_edges)))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode=args.node_weight_mode,
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
    )
    device = torch.device(args.device)
    projection_model = (
        load_model(Path(args.stage1_checkpoint), assigner.input_dim, device)
        if args.stage1_checkpoint
        else None
    )

    compare_rows: list[dict[str, object]] = []
    dp_edge_rows: list[dict[str, object]] = []
    dp_region_rows: list[dict[str, object]] = []

    for paper_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
        scores, _ = task_node_expert_scores(
            task,
            assigner,
            projection_model=projection_model,
            device=device,
        )
        brute_cut, _, brute_j, _, _, _ = teacher_labels_bruteforce(nodes, edges, task.author_ids, scores)
        dp = exact_dp_teacher_labels(nodes, edges, task.author_ids, scores)
        j_delta = dp.best_j - brute_j
        j_equal = abs(j_delta) <= args.j_tol
        cut_equal = set(dp.cut_edges) == set(brute_cut)
        combo_count = math.comb(len(edges), len(task.author_ids) - 1) if 0 <= len(task.author_ids) - 1 <= len(edges) else 0

        compare_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "team_size": len(task.author_ids),
                "node_count": len(nodes),
                "combination_count": combo_count,
                "bruteforce_j": f"{brute_j:.12g}" if brute_j != -math.inf else "",
                "dp_j": f"{dp.best_j:.12g}" if dp.best_j != -math.inf else "",
                "j_delta": f"{j_delta:.12g}" if brute_j != -math.inf and dp.best_j != -math.inf else "",
                "j_equal": int(j_equal),
                "cut_equal": int(cut_equal),
                "bruteforce_cuts": format_edges(tuple(brute_cut), row_by_node),
                "dp_cuts": format_edges(tuple(dp.cut_edges), row_by_node),
                "dp_root_state_count": dp.root_state_count,
                "dp_state_count_total": dp.state_count_total,
                "dp_state_count_max_node": dp.state_count_max_node,
            }
        )

        for parent, child in edges:
            parent_row = row_by_node.get(parent, {})
            child_row = row_by_node.get(child, {})
            dp_edge_rows.append(
                {
                    "paper_id": task.paper_id,
                    "parent_node_id": parent,
                    "parent_node_name": parent_row.get("node_name", ""),
                    "child_node_id": child,
                    "child_node_name": child_row.get("node_name", ""),
                    "dp_label_cut": dp.labels.get((parent, child), 0),
                    "dp_best_j": "" if dp.best_j == -math.inf else f"{dp.best_j:.10g}",
                }
            )

        for region_idx, region in enumerate(dp.regions):
            node_names = [str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in sorted(region.node_ids)]
            dp_region_rows.append(
                {
                    "paper_id": task.paper_id,
                    "region_idx": region_idx,
                    "assigned_author_id": task.author_ids[region.expert_idx],
                    "region_score": f"{region.score:.10g}",
                    "node_ids": ",".join(sorted(region.node_ids)),
                    "node_names": " | ".join(node_names),
                }
            )

        print(
            json.dumps(
                {
                    "paper_index": paper_idx,
                    "paper_id": task.paper_id,
                    "bruteforce_j": None if brute_j == -math.inf else round(brute_j, 10),
                    "dp_j": None if dp.best_j == -math.inf else round(dp.best_j, 10),
                    "j_equal": bool(j_equal),
                    "cut_equal": bool(cut_equal),
                    "dp_root_states": dp.root_state_count,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    write_tsv(out_dir / "dp_compare.tsv", compare_rows)
    write_tsv(out_dir / "dp_edge_labels.tsv", dp_edge_rows)
    write_tsv(out_dir / "dp_region_assignments.tsv", dp_region_rows)
    run_config = {
        "sample_jsonl": str(paths.sample_jsonl),
        "role_descriptions_jsonl": str(paths.role_descriptions_jsonl),
        "role_embeddings_npy": str(paths.role_embeddings_npy),
        "history_embeddings_npy": str(paths.history_embeddings_npy),
        "history_paper_fos_weights_tsv": str(paths.history_paper_fos_weights_tsv),
        "taxonomy_edges": args.taxonomy_edges,
        "node_weight_mode": args.node_weight_mode,
        "stage1_checkpoint": args.stage1_checkpoint,
        "stage1_checkpoint_sha256": (
            file_sha256(Path(args.stage1_checkpoint)) if args.stage1_checkpoint else ""
        ),
        "device": args.device,
        "score_space": (
            "stage1_projected_cosine" if args.stage1_checkpoint else "raw_untrained_embedding_dot_product"
        ),
        "max_papers": args.max_papers,
        "j_tol": args.j_tol,
        "papers": len(compare_rows),
        "j_equal_count": sum(int(row["j_equal"]) for row in compare_rows),
        "cut_equal_count": sum(int(row["cut_equal"]) for row in compare_rows),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_config, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
