"""Core operations for Stage-2 responsibility-assignment ablations.

The helpers in this module deliberately separate the three ablation axes:

* local-teacher labels are generated from gold-author node scores only;
* the local-edge student remains a model/configuration choice elsewhere; and
* independent owner decoding changes only the owner assignment for fixed
  predicted regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


Edge = tuple[str, str]
NodeExpertScores = Mapping[tuple[str, str], float]


@dataclass(frozen=True)
class LocalTeacherLabels:
    """Node-local gold owners and labels for edges with two valid endpoints."""

    node_owners: dict[str, str]
    node_owner_scores: dict[str, float]
    edge_labels: dict[Edge, int]
    edge_skip_reasons: dict[Edge, str]

    @property
    def effective_edge_count(self) -> int:
        return len(self.edge_labels)


@dataclass(frozen=True)
class MergedOwnerResponsibility:
    """All independently selected regions owned by one deduplicated expert."""

    expert_id: str
    source_region_indices: tuple[int, ...]
    node_ids: tuple[str, ...]
    score: float


def local_teacher_edge_labels(
    *,
    nodes: Sequence[str],
    edges: Sequence[Edge],
    gold_authors: Sequence[str],
    scores: NodeExpertScores,
) -> LocalTeacherLabels:
    """Apply the node-wise local-teacher rule.

    Ties follow the source gold-author order.  A node without any valid
    gold-author score receives no owner.  Consequently, an edge is labeled
    only when both endpoints have a local owner.
    """

    author_order = {
        str(author_id): index
        for index, author_id in enumerate(dict.fromkeys(str(value) for value in gold_authors))
    }
    node_owners: dict[str, str] = {}
    node_owner_scores: dict[str, float] = {}
    for node_id in nodes:
        candidates = [
            (str(author_id), float(scores[(node_id, str(author_id))]))
            for author_id in author_order
            if (node_id, str(author_id)) in scores
        ]
        if not candidates:
            continue
        owner, score = max(
            candidates,
            key=lambda item: (item[1], -author_order[item[0]]),
        )
        node_owners[node_id] = owner
        node_owner_scores[node_id] = score

    edge_labels: dict[Edge, int] = {}
    edge_skip_reasons: dict[Edge, str] = {}
    for edge in edges:
        parent, child = edge
        missing = [
            endpoint
            for endpoint, node_id in (("parent", parent), ("child", child))
            if node_id not in node_owners
        ]
        if missing:
            edge_skip_reasons[edge] = (
                "missing_" + "_and_".join(missing) + "_positive_candidate_set"
            )
            continue
        edge_labels[edge] = int(node_owners[parent] != node_owners[child])

    return LocalTeacherLabels(
        node_owners=node_owners,
        node_owner_scores=node_owner_scores,
        edge_labels=edge_labels,
        edge_skip_reasons=edge_skip_reasons,
    )


def select_independent_region_owners(
    region_scores: Sequence[Mapping[str, float]],
) -> list[tuple[int, str, float]]:
    """Select the best owner for every region without a uniqueness constraint."""

    selected: list[tuple[int, str, float]] = []
    for region_idx, scores in enumerate(region_scores):
        if not scores:
            continue
        expert_id, score = min(
            ((str(expert_id), float(score)) for expert_id, score in scores.items()),
            key=lambda item: (-item[1], item[0]),
        )
        selected.append((region_idx, expert_id, score))
    return selected


def merge_owner_responsibilities(
    *,
    regions: Sequence[Sequence[str]],
    selected: Sequence[tuple[int, str, float]],
    excluded_node_ids: Sequence[str] = ("__root__", "__task_root__"),
) -> list[MergedOwnerResponsibility]:
    """Merge all regions selected by the same expert.

    The expert roster is deduplicated even when its merged non-root node set is
    empty (for example, when the expert owns only a virtual-root region).
    Scores are summed across the expert's source regions for deterministic
    owner-only ranking.
    """

    excluded = set(excluded_node_ids)
    source_regions: dict[str, list[int]] = {}
    nodes_by_expert: dict[str, list[str]] = {}
    seen_nodes: dict[str, set[str]] = {}
    score_by_expert: dict[str, float] = {}
    for region_idx, expert_id, score in selected:
        if region_idx < 0 or region_idx >= len(regions):
            raise IndexError(f"region index outside range: {region_idx}")
        expert_id = str(expert_id)
        source_regions.setdefault(expert_id, []).append(int(region_idx))
        nodes_by_expert.setdefault(expert_id, [])
        seen_nodes.setdefault(expert_id, set())
        score_by_expert[expert_id] = score_by_expert.get(expert_id, 0.0) + float(score)
        for node_id in regions[region_idx]:
            node_id = str(node_id)
            if node_id in excluded or node_id in seen_nodes[expert_id]:
                continue
            seen_nodes[expert_id].add(node_id)
            nodes_by_expert[expert_id].append(node_id)

    merged = [
        MergedOwnerResponsibility(
            expert_id=expert_id,
            source_region_indices=tuple(source_regions[expert_id]),
            node_ids=tuple(nodes_by_expert[expert_id]),
            score=score_by_expert[expert_id],
        )
        for expert_id in source_regions
    ]
    merged.sort(
        key=lambda item: (
            -item.score,
            item.source_region_indices[0],
            item.expert_id,
        )
    )
    return merged
