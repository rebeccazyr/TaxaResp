"""Assignment-aware Stage-2 inference over taxonomy-tree partitions.

The learned edge classifier defines an independent Bernoulli probability for
each taxonomy edge.  We enumerate the highest-probability cut configurations,
solve the unique region-owner assignment exactly for every resulting
partition, and rerank candidates with the joint objective

    mean_cut_log_likelihood + eta * normalized_assignment_score.

When the beam covers all ``2 ** |E|`` configurations, the decoder is exact for
the supplied per-edge probabilities and candidate expert pool.  Otherwise it
is a deterministic k-best approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


Edge = tuple[str, str]
ExpertRanking = Mapping[str, Sequence[tuple[str, float]]]


@dataclass(frozen=True)
class JointPartitionCandidate:
    cut_pairs: tuple[Edge, ...]
    regions: tuple[tuple[str, ...], ...]
    selected: tuple[tuple[int, str, float], ...]
    cut_log_likelihood: float
    assignment_score: float
    map_hamming_distance: int

    @property
    def region_count(self) -> int:
        return len(self.regions)

    def joint_score(self, eta: float) -> float:
        return self.cut_log_likelihood + float(eta) * self.assignment_score


def _clamped_probability(value: float, epsilon: float) -> float:
    return min(1.0 - epsilon, max(epsilon, float(value)))


def independent_map_cut_set(
    edges: Sequence[Edge],
    probabilities: Mapping[Edge, float],
) -> frozenset[Edge]:
    return frozenset(edge for edge in edges if float(probabilities.get(edge, 0.0)) >= 0.5)


def cut_log_likelihood(
    edges: Sequence[Edge],
    probabilities: Mapping[Edge, float],
    cut_pairs: frozenset[Edge] | set[Edge],
    *,
    epsilon: float = 1.0e-7,
) -> float:
    total = 0.0
    for edge in edges:
        probability = _clamped_probability(probabilities.get(edge, 0.0), epsilon)
        total += math.log(probability if edge in cut_pairs else 1.0 - probability)
    return total / max(1, len(edges))


def top_k_cut_sets(
    edges: Sequence[Edge],
    probabilities: Mapping[Edge, float],
    *,
    beam_size: int,
    extra_thresholds: Sequence[float] = (),
    epsilon: float = 1.0e-7,
) -> list[frozenset[Edge]]:
    """Return deterministic k-best Bernoulli cut configurations.

    Every configuration can be represented as flips from the independent MAP
    configuration.  Its likelihood penalty is the sum of non-negative edge
    flip costs ``abs(log(p) - log(1-p))``.  Retaining the best ``beam_size``
    partial subsets after every edge therefore yields the global k-best flip
    subsets for the independent edge model.
    """

    if beam_size < 1:
        raise ValueError("beam_size must be at least 1")
    ordered_edges = list(edges)
    map_cuts = independent_map_cut_set(ordered_edges, probabilities)
    penalties = []
    for edge in ordered_edges:
        probability = _clamped_probability(probabilities.get(edge, 0.0), epsilon)
        penalties.append(abs(math.log(probability) - math.log(1.0 - probability)))

    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for edge_idx, penalty in enumerate(penalties):
        expanded = beam + [
            (cost + penalty, flips + (edge_idx,))
            for cost, flips in beam
        ]
        expanded.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        beam = expanded[:beam_size]

    candidates: list[frozenset[Edge]] = []
    seen: set[frozenset[Edge]] = set()

    def add(cut_set: frozenset[Edge]) -> None:
        if cut_set not in seen:
            seen.add(cut_set)
            candidates.append(cut_set)

    for _, flips in beam:
        cut_set = set(map_cuts)
        for edge_idx in flips:
            edge = ordered_edges[edge_idx]
            if edge in cut_set:
                cut_set.remove(edge)
            else:
                cut_set.add(edge)
        add(frozenset(cut_set))

    for threshold in extra_thresholds:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"extra threshold outside [0,1]: {threshold}")
        add(
            frozenset(
                edge
                for edge in ordered_edges
                if float(probabilities.get(edge, 0.0)) >= float(threshold)
            )
        )
    add(frozenset())
    add(frozenset(ordered_edges))
    return candidates


def connected_regions(
    nodes: Sequence[str],
    edges: Sequence[Edge],
    cut_pairs: frozenset[Edge] | set[Edge],
) -> tuple[tuple[str, ...], ...]:
    adjacency = {node_id: [] for node_id in nodes}
    for parent, child in edges:
        if (parent, child) in cut_pairs or (child, parent) in cut_pairs:
            continue
        adjacency.setdefault(parent, []).append(child)
        adjacency.setdefault(child, []).append(parent)

    seen: set[str] = set()
    regions: list[tuple[str, ...]] = []
    for start in nodes:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        region: list[str] = []
        while stack:
            current = stack.pop()
            region.append(current)
            for neighbor in adjacency.get(current, []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        regions.append(tuple(region))
    return tuple(regions)


def assign_region_owners(
    regions: Sequence[Sequence[str]],
    rankings: ExpertRanking,
    candidate_pool: Sequence[str],
    node_weights: Mapping[str, float] | None = None,
) -> tuple[tuple[tuple[int, str, float], ...], float]:
    experts = sorted(set(candidate_pool))
    if not regions or not experts:
        return (), 0.0
    expert_to_col = {expert_id: idx for idx, expert_id in enumerate(experts)}
    matrix = np.zeros((len(regions), len(experts)), dtype=np.float64)
    node_scores = {
        node_id: {expert_id: float(score) for expert_id, score in ranking}
        for node_id, ranking in rankings.items()
    }
    weights = {
        node_id: max(0.0, float((node_weights or {}).get(node_id, 1.0)))
        for region in regions
        for node_id in region
    }
    total_weight = sum(weights.values())
    for region_idx, region in enumerate(regions):
        for node_id in region:
            for expert_id, score in node_scores.get(node_id, {}).items():
                col = expert_to_col.get(expert_id)
                if col is not None:
                    matrix[region_idx, col] += weights[node_id] * score

    row_ind, col_ind = linear_sum_assignment(matrix, maximize=True)
    selected = tuple(
        (int(row), experts[int(col)], float(matrix[int(row), int(col)]))
        for row, col in zip(row_ind, col_ind)
    )
    normalized_score = float(sum(score for _, _, score in selected)) / max(total_weight, 1.0e-12)
    return selected, normalized_score


def enumerate_partition_candidates(
    *,
    nodes: Sequence[str],
    edges: Sequence[Edge],
    probabilities: Mapping[Edge, float],
    rankings: ExpertRanking,
    candidate_pool: Sequence[str],
    node_weights: Mapping[str, float] | None = None,
    beam_size: int,
    extra_thresholds: Sequence[float] = (),
) -> list[JointPartitionCandidate]:
    map_cuts = independent_map_cut_set(edges, probabilities)
    candidates: list[JointPartitionCandidate] = []
    for cut_set in top_k_cut_sets(
        edges,
        probabilities,
        beam_size=beam_size,
        extra_thresholds=extra_thresholds,
    ):
        regions = connected_regions(nodes, edges, cut_set)
        selected, assignment_score = assign_region_owners(
            regions,
            rankings,
            candidate_pool,
            node_weights=node_weights,
        )
        candidates.append(
            JointPartitionCandidate(
                cut_pairs=tuple(edge for edge in edges if edge in cut_set),
                regions=regions,
                selected=selected,
                cut_log_likelihood=cut_log_likelihood(edges, probabilities, cut_set),
                assignment_score=assignment_score,
                map_hamming_distance=len(cut_set.symmetric_difference(map_cuts)),
            )
        )
    return candidates


def select_joint_candidate(
    candidates: Sequence[JointPartitionCandidate],
    *,
    eta: float,
) -> JointPartitionCandidate:
    if eta < 0.0:
        raise ValueError("eta must be non-negative")
    if not candidates:
        raise ValueError("no partition candidates")
    return max(
        candidates,
        key=lambda candidate: (
            candidate.joint_score(eta),
            candidate.cut_log_likelihood,
            candidate.assignment_score,
            -candidate.region_count,
            candidate.cut_pairs,
        ),
    )


def decode_assignment_aware(
    *,
    nodes: Sequence[str],
    edges: Sequence[Edge],
    probabilities: Mapping[Edge, float],
    rankings: ExpertRanking,
    candidate_pool: Sequence[str],
    node_weights: Mapping[str, float] | None = None,
    eta: float,
    beam_size: int,
    extra_thresholds: Sequence[float] = (),
) -> tuple[JointPartitionCandidate, int]:
    candidates = enumerate_partition_candidates(
        nodes=nodes,
        edges=edges,
        probabilities=probabilities,
        rankings=rankings,
        candidate_pool=candidate_pool,
        node_weights=node_weights,
        beam_size=beam_size,
        extra_thresholds=extra_thresholds,
    )
    return select_joint_candidate(candidates, eta=eta), len(candidates)
