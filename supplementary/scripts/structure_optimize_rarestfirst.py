#!/usr/bin/env python3
"""Add responsibility structure to an existing RarestFirst prediction.

This is deliberately a minimal extension of the KDD'09 reproduction:

* RarestFirst still chooses the rarest skill, collaboration-graph center,
  nearest skill providers, and native roster size.
* This script changes only the responsibility assignment.  Instead of mapping
  every task-tree node independently to its most similar required skill, it
  cuts the task tree into K connected regions and assigns the K RarestFirst
  providers to those regions one-to-one.

For a task-tree node u and a RarestFirst provider e, the compatibility is the
maximum character-TF-IDF similarity between u's role text and any target skill
that RarestFirst assigned to e.  For a fixed partition, maximum-weight
Hungarian matching gives the injective region-to-provider assignment.  A beam
search over cut sets supplies the partition.

The original roster is unchanged whenever its size does not exceed the number
of task-tree nodes.  In the mathematically infeasible K > |V| case, the solver
uses K=|V| and Hungarian matching selects the best subset of the original
providers; this exception is recorded explicitly in every output.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KDD_ROOT = REPO_ROOT
DEFAULT_SOURCE = REPO_ROOT / "results/baselines/KDD09-1-predictions.jsonl"
DEFAULT_ROLES = (
    DEFAULT_KDD_ROOT
    / "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
    / "stage1_task_node_role_descriptions.jsonl"
)
DEFAULT_OUT = REPO_ROOT / "outputs/rarestfirst_structure_optimized_dblp"


@dataclass(frozen=True)
class PartitionResult:
    k: int
    cut_mask: int
    objective: float
    regions: tuple[tuple[str, ...], ...]
    owners: tuple[str, ...]
    owner_scores: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-predictions", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--role-descriptions-jsonl", type=Path, default=DEFAULT_ROLES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--graph-setting", default="large_weight")
    parser.add_argument("--beam-size", type=int, default=64)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=0,
        help="Debug-only limit; zero processes the complete split.",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield row


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def exact_metrics(prediction: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    predicted = set(dedupe(prediction))
    target = set(dedupe(gold))
    hits = len(predicted & target)
    precision = safe_div(hits, len(predicted))
    recall = safe_div(hits, len(target))
    return {
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2.0 * precision * recall, precision + recall),
        "size_error": float(abs(len(predicted) - len(target))),
    }


def recover_skill_surface(skill: str, title: str) -> str:
    """Use the same deterministic stem-to-title bridge as current evaluation."""

    import re

    tokens = re.findall(r"[A-Za-z0-9]+", title.lower())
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


def role_rows_by_paper(path: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(path):
        output[str(row["paper_id"])].append(row)
    return dict(output)


def tree_nodes_and_edges(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[tuple[str, str]], dict[str, Mapping[str, Any]]]:
    row_by_node = {str(row["node_id"]): row for row in rows}
    nodes = list(row_by_node)
    node_set = set(nodes)
    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    for row in rows:
        child = str(row["node_id"])
        for parent in row.get("tree_parent_node_ids") or []:
            edge = (str(parent), child)
            if (
                edge[0] in node_set
                and edge[1] in node_set
                and edge[0] != edge[1]
                and edge not in seen_edges
            ):
                seen_edges.add(edge)
                edges.append(edge)
    if not nodes:
        raise ValueError("Empty task tree")
    if len(edges) != len(nodes) - 1:
        raise ValueError(
            f"Expected a tree with |E|=|V|-1, got |V|={len(nodes)}, |E|={len(edges)}"
        )
    return nodes, edges, row_by_node


def component_indices(
    node_count: int,
    edge_indices: Sequence[tuple[int, int]],
    cut_mask: int,
) -> tuple[tuple[int, ...], ...]:
    adjacency = [[] for _ in range(node_count)]
    for edge_idx, (left, right) in enumerate(edge_indices):
        if cut_mask & (1 << edge_idx):
            continue
        adjacency[left].append(right)
        adjacency[right].append(left)
    seen = [False] * node_count
    regions: list[tuple[int, ...]] = []
    for start in range(node_count):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        region: list[int] = []
        while stack:
            current = stack.pop()
            region.append(current)
            for neighbor in adjacency[current]:
                if not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)
        regions.append(tuple(sorted(region)))
    return tuple(regions)


def evaluate_cut_mask(
    *,
    nodes: Sequence[str],
    edge_indices: Sequence[tuple[int, int]],
    cut_mask: int,
    experts: Sequence[str],
    weighted_scores: np.ndarray,
    total_weight: float,
) -> PartitionResult:
    index_regions = component_indices(len(nodes), edge_indices, cut_mask)
    region_scores = np.vstack(
        [
            weighted_scores[np.asarray(region, dtype=np.int64)].sum(axis=0)
            for region in index_regions
        ]
    )
    row_ind, col_ind = linear_sum_assignment(region_scores, maximize=True)
    owner_by_region = {
        int(row): (experts[int(col)], float(region_scores[int(row), int(col)]))
        for row, col in zip(row_ind, col_ind)
    }
    owners = tuple(owner_by_region[idx][0] for idx in range(len(index_regions)))
    owner_scores = tuple(
        owner_by_region[idx][1] for idx in range(len(index_regions))
    )
    return PartitionResult(
        k=len(index_regions),
        cut_mask=cut_mask,
        objective=float(sum(owner_scores)) / max(total_weight, 1.0e-12),
        regions=tuple(
            tuple(nodes[idx] for idx in region) for region in index_regions
        ),
        owners=owners,
        owner_scores=owner_scores,
    )


def optimize_fixed_roster_partition(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    experts: Sequence[str],
    node_expert_scores: np.ndarray,
    node_weights: Sequence[float],
    target_k: int,
    beam_size: int,
) -> PartitionResult:
    """Find a high-scoring K-region partition; matching is exact per partition."""

    if target_k < 1 or target_k > min(len(nodes), len(experts)):
        raise ValueError(
            f"Invalid K={target_k} for {len(nodes)} nodes and {len(experts)} experts"
        )
    node_to_index = {node_id: index for index, node_id in enumerate(nodes)}
    edge_indices = [
        (node_to_index[parent], node_to_index[child]) for parent, child in edges
    ]
    weights = np.asarray(node_weights, dtype=np.float64)
    weighted_scores = np.asarray(node_expert_scores, dtype=np.float64) * weights[:, None]
    total_weight = float(weights.sum())
    cache: dict[int, PartitionResult] = {}

    def evaluate(mask: int) -> PartitionResult:
        result = cache.get(mask)
        if result is None:
            result = evaluate_cut_mask(
                nodes=nodes,
                edge_indices=edge_indices,
                cut_mask=mask,
                experts=experts,
                weighted_scores=weighted_scores,
                total_weight=total_weight,
            )
            cache[mask] = result
        return result

    current_masks = [0]
    if target_k == 1:
        return evaluate(0)
    for _k in range(2, target_k + 1):
        expanded: set[int] = set()
        for mask in current_masks:
            for edge_index in range(len(edges)):
                bit = 1 << edge_index
                if not mask & bit:
                    expanded.add(mask | bit)
        if not expanded:
            raise ValueError(f"Could not expand tree partition to K={target_k}")
        ranked = sorted(
            (evaluate(mask) for mask in expanded),
            key=lambda item: (-item.objective, item.cut_mask, item.owners),
        )
        current_masks = [item.cut_mask for item in ranked[:beam_size]]
    return evaluate(current_masks[0])


def validate_solution(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    source_roster: Sequence[str],
    target_k: int,
    solution: PartitionResult,
) -> None:
    """Fail closed if an emitted solution violates the paper's assumptions."""

    flattened = [node_id for region in solution.regions for node_id in region]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(nodes):
        raise ValueError("Responsibility regions do not partition the complete task tree")
    if solution.k != target_k or len(solution.regions) != target_k:
        raise ValueError("Unexpected number of responsibility regions")
    if len(solution.owners) != target_k or len(set(solution.owners)) != target_k:
        raise ValueError("Region owners are not injective")
    if not set(solution.owners) <= set(source_roster):
        raise ValueError("Structured owner is outside the RarestFirst roster")
    if target_k == len(source_roster) and set(solution.owners) != set(source_roster):
        raise ValueError("A feasible RarestFirst roster was not preserved")

    adjacency: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    for region in solution.regions:
        allowed = set(region)
        reached = {region[0]}
        stack = [region[0]]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor in allowed and neighbor not in reached:
                    reached.add(neighbor)
                    stack.append(neighbor)
        if reached != allowed:
            raise ValueError(f"Disconnected responsibility region: {region}")


def node_expert_compatibility(
    *,
    prediction: Mapping[str, Any],
    role_rows: Sequence[Mapping[str, Any]],
    experts: Sequence[str],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Lift RarestFirst's skill-provider mapping to node-provider scores."""

    skill_to_provider = {
        str(skill): str(provider)
        for skill, provider in (prediction.get("skill_to_provider") or {}).items()
        if provider is not None
    }
    skills = [
        str(skill)
        for skill in prediction.get("target_skills") or []
        if str(skill) in skill_to_provider
    ]
    if not skills:
        raise ValueError(f"{prediction.get('paper_id')} has no assigned target skills")
    title = str(prediction.get("title") or "")
    skill_texts = [recover_skill_surface(skill, title) for skill in skills]
    node_texts = [
        " ".join(
            [
                str(row.get("node_name") or ""),
                str(row.get("role_description") or ""),
            ]
        )
        for row in role_rows
    ]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        lowercase=True,
        norm="l2",
        min_df=1,
    )
    matrix = vectorizer.fit_transform(skill_texts + node_texts)
    similarities = (matrix[len(skills) :] @ matrix[: len(skills)].T).toarray()
    scores = np.zeros((len(role_rows), len(experts)), dtype=np.float64)
    expert_to_index = {expert: index for index, expert in enumerate(experts)}
    for skill_index, skill in enumerate(skills):
        expert_index = expert_to_index.get(skill_to_provider[skill])
        if expert_index is None:
            continue
        scores[:, expert_index] = np.maximum(
            scores[:, expert_index], similarities[:, skill_index]
        )
    return scores, skills, {
        "skill_texts": skill_texts,
        "zero_score_nodes": int(np.count_nonzero(scores.max(axis=1) <= 0.0)),
        "mean_best_node_score": float(np.mean(scores.max(axis=1))),
    }


def solve_prediction(
    prediction: Mapping[str, Any],
    role_rows: Sequence[Mapping[str, Any]],
    beam_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    paper_id = str(prediction["paper_id"])
    source_roster = dedupe(prediction.get("assigned_provider_ids") or [])
    if str(prediction.get("status")) != "success" or not source_roster:
        row = {
            "paper_id": paper_id,
            "method": "RarestFirst-Struct",
            "status": str(prediction.get("status") or "empty_roster"),
            "predictions": [],
            "predicted_author_ids": [],
            "ground_truth": dedupe(prediction.get("gt_author_ids") or []),
        }
        return row, [], {"paper_id": paper_id, "status": row["status"]}

    nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
    scores, skills, score_audit = node_expert_compatibility(
        prediction=prediction,
        role_rows=[row_by_node[node_id] for node_id in nodes],
        experts=source_roster,
    )
    node_weights = [
        max(0.0, float(row_by_node[node_id].get("node_weight") or 1.0))
        for node_id in nodes
    ]
    target_k = min(len(source_roster), len(nodes))
    started = time.perf_counter()
    solution = optimize_fixed_roster_partition(
        nodes=nodes,
        edges=edges,
        experts=source_roster,
        node_expert_scores=scores,
        node_weights=node_weights,
        target_k=target_k,
        beam_size=beam_size,
    )
    validate_solution(
        nodes=nodes,
        edges=edges,
        source_roster=source_roster,
        target_k=target_k,
        solution=solution,
    )
    runtime = time.perf_counter() - started
    selected_roster = dedupe(solution.owners)
    prediction_row = {
        "paper_id": paper_id,
        "method": "RarestFirst-Struct",
        "status": "success",
        "predictions": selected_roster,
        "predicted_author_ids": selected_roster,
        "ground_truth": dedupe(prediction.get("gt_author_ids") or []),
        "source_rarestfirst_roster": source_roster,
        "source_center_author_id": prediction.get("center_author_id"),
        "source_graph_setting": prediction.get("graph_setting"),
        "assignment_objective": solution.objective,
        "source_roster_preserved": selected_roster == source_roster
        or set(selected_roster) == set(source_roster),
        "cardinality_capped_by_node_count": target_k < len(source_roster),
    }
    region_rows: list[dict[str, Any]] = []
    node_assignments: list[dict[str, Any]] = []
    for region_index, (region, owner, owner_score) in enumerate(
        zip(solution.regions, solution.owners, solution.owner_scores)
    ):
        region_rows.append(
            {
                "paper_id": paper_id,
                "region_idx": region_index,
                "assigned_author_id": owner,
                "region_score": owner_score,
                "node_ids": ",".join(region),
            }
        )
        for node_id in region:
            if node_id == "__root__":
                continue
            node_assignments.append(
                {
                    "node_id": node_id,
                    "owner_id": owner,
                    "region_idx": region_index,
                }
            )
    structured_row = {
        "paper_id": paper_id,
        "dataset": "dblp",
        "method": "RarestFirst-Struct",
        "status": "success",
        "assignment_source": "fixed_roster_connected_partition_optimization",
        "predicted_team_ids": selected_roster,
        "source_predicted_team_ids": source_roster,
        "source_roster_preserved": prediction_row["source_roster_preserved"],
        "cardinality_capped_by_node_count": prediction_row[
            "cardinality_capped_by_node_count"
        ],
        "target_skills": skills,
        "objective": solution.objective,
        "regions": region_rows,
        "node_assignments": node_assignments,
        "runtime_seconds": runtime,
        **score_audit,
    }
    return prediction_row, region_rows, structured_row


def main() -> None:
    args = parse_args()
    if args.beam_size < 1:
        raise ValueError("--beam-size must be positive")
    role_map = role_rows_by_paper(args.role_descriptions_jsonl)
    source_rows = [
        row
        for row in iter_jsonl(args.source_predictions)
        if str(row.get("graph_setting")) == args.graph_setting
    ]
    if args.max_papers > 0:
        source_rows = source_rows[: args.max_papers]
    if not source_rows:
        raise ValueError(
            f"No {args.graph_setting!r} rows in {args.source_predictions}"
        )

    prediction_rows: list[dict[str, Any]] = []
    region_rows: list[dict[str, Any]] = []
    structured_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    for task_index, source in enumerate(source_rows, start=1):
        paper_id = str(source["paper_id"])
        roles = role_map.get(paper_id)
        if not roles:
            raise ValueError(f"Missing task-tree role rows for {paper_id}")
        prediction, regions, structured = solve_prediction(
            source, roles, args.beam_size
        )
        prediction_rows.append(prediction)
        region_rows.extend(regions)
        structured_rows.append(structured)
        metrics = exact_metrics(
            prediction.get("predictions") or [],
            prediction.get("ground_truth") or [],
        )
        task_rows.append(
            {
                "paper_id": paper_id,
                "status": prediction["status"],
                "source_team_size": len(
                    dedupe(prediction.get("source_rarestfirst_roster") or [])
                ),
                "pred_team_size": len(dedupe(prediction.get("predictions") or [])),
                "gold_team_size": len(dedupe(prediction.get("ground_truth") or [])),
                "exact_precision": metrics["precision"],
                "exact_recall": metrics["recall"],
                "exact_f1": metrics["f1"],
                "size_error": metrics["size_error"],
                "assignment_objective": prediction.get("assignment_objective"),
                "cardinality_capped_by_node_count": bool(
                    prediction.get("cardinality_capped_by_node_count")
                ),
            }
        )
        if args.progress_every > 0 and (
            task_index == 1
            or task_index % args.progress_every == 0
            or task_index == len(source_rows)
        ):
            print(
                json.dumps(
                    {
                        "task": task_index,
                        "tasks": len(source_rows),
                        "paper_id": paper_id,
                        "source_k": task_rows[-1]["source_team_size"],
                        "structured_k": task_rows[-1]["pred_team_size"],
                    }
                ),
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "native_size_predictions.jsonl", prediction_rows)
    write_tsv(args.out_dir / "region_assignments.tsv", region_rows)
    write_jsonl(args.out_dir / "structured_assignments.jsonl", structured_rows)
    write_tsv(args.out_dir / "task_metrics.tsv", task_rows)
    successful = [row for row in task_rows if row["status"] == "success"]
    summary = {
        "method": "RarestFirst-Struct",
        "source_predictions": str(args.source_predictions),
        "role_descriptions_jsonl": str(args.role_descriptions_jsonl),
        "graph_setting": args.graph_setting,
        "beam_size": args.beam_size,
        "tasks": len(task_rows),
        "successful_tasks": len(successful),
        "source_roster_unchanged_tasks": sum(
            not bool(row["cardinality_capped_by_node_count"])
            for row in successful
        ),
        "cardinality_capped_tasks": sum(
            bool(row["cardinality_capped_by_node_count"])
            for row in successful
        ),
        "macro_exact_f1_percent": 100.0
        * float(np.mean([float(row["exact_f1"]) for row in task_rows])),
        "size_mae": float(np.mean([float(row["size_error"]) for row in task_rows])),
        "mean_source_team_size": float(
            np.mean([int(row["source_team_size"]) for row in task_rows])
        ),
        "mean_structured_team_size": float(
            np.mean([int(row["pred_team_size"]) for row in task_rows])
        ),
        "constraints": {
            "complete_task_tree_partition": True,
            "connected_regions": True,
            "one_owner_per_region": True,
            "injective_region_owners": True,
            "test_time_gold_roster_or_team_size_used": False,
        },
        "optimization_note": (
            "RarestFirst roster selection is unchanged. Beam search optimizes the "
            "connected cut set; Hungarian matching is exact for each visited cut set."
        ),
    }
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
