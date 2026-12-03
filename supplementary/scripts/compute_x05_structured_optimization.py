#!/usr/bin/env python3
"""Compute the DBLP X05 Raw-SO and Aligned-SO comparison rows.

The two variants share the same task trees, split-level candidate pools,
per-node Top-M retrieval budget, connected-partition search, injective owner
assignment, and validation-only team-size calibration.  They differ only in
the node--expert score space:

* Raw-SO uses the frozen encoder cosine before Stage-1 alignment.
* Aligned-SO uses the cosine after the frozen Stage-1 projection checkpoint.

For a partition C, the score is the node-weighted assignment objective used by
the existing TaxaResp inference code, normalized by total task-tree weight.
The native team size is selected by maximizing score(C) - lambda * |C|.  The
script tunes lambda on the 2018 development split for macro Exact F1 (Size MAE
breaks ties), freezes it, and reports the formal 2019 test metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KDD_ROOT = REPO_ROOT.parent / "expert_finding/OpeNTF/kdd"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs/x05_structured_optimization_dblp"


@dataclass(frozen=True)
class PartitionResult:
    k: int
    cut_mask: int
    objective: float
    regions: tuple[tuple[str, ...], ...]
    owners: tuple[str, ...]
    owner_scores: tuple[float, ...]


@dataclass(frozen=True)
class TaskSearchResult:
    paper_id: str
    gold: tuple[str, ...]
    nodes: tuple[str, ...]
    direct_node_ids: frozenset[str]
    node_weights: Mapping[str, float]
    by_k: tuple[PartitionResult, ...]
    runtime_seconds: float
    candidate_pool_size: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kdd-root", type=Path, default=DEFAULT_KDD_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--stage1-checkpoint",
        type=Path,
        default=DEFAULT_KDD_ROOT
        / "cache/stage1_projection_epoch3/checkpoint_epoch_0003.pt",
    )
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument("--beam-size", type=int, default=32)
    parser.add_argument("--max-regions", type=int, default=24)
    parser.add_argument(
        "--lambda-grid",
        default=(
            "0,0.00025,0.0005,0.00075,0.001,0.00125,0.0015,0.00175,"
            "0.002,0.00225,0.0025,0.003,0.004,0.005,0.0075,0.01,0.015,"
            "0.02,0.03,0.04,0.05,0.075,0.1,0.15,0.2"
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-papers",
        type=int,
        default=0,
        help="Debug-only task limit; zero evaluates all 500 tasks per split.",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def task_exact_metrics(prediction: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    predicted = set(dedupe(prediction))
    target = set(dedupe(gold))
    hits = len(predicted & target)
    precision = safe_div(hits, len(predicted))
    recall = safe_div(hits, len(target))
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "size_error": float(abs(len(predicted) - len(target))),
    }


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
        [weighted_scores[np.asarray(region, dtype=np.int64)].sum(axis=0) for region in index_regions]
    )
    row_ind, col_ind = linear_sum_assignment(region_scores, maximize=True)
    owner_by_region: dict[int, tuple[str, float]] = {
        int(row): (experts[int(col)], float(region_scores[int(row), int(col)]))
        for row, col in zip(row_ind, col_ind)
    }
    owners = tuple(owner_by_region[idx][0] for idx in range(len(index_regions)))
    owner_scores = tuple(owner_by_region[idx][1] for idx in range(len(index_regions)))
    objective = float(sum(owner_scores)) / max(total_weight, 1.0e-12)
    return PartitionResult(
        k=len(index_regions),
        cut_mask=cut_mask,
        objective=objective,
        regions=tuple(tuple(nodes[idx] for idx in region) for region in index_regions),
        owners=owners,
        owner_scores=owner_scores,
    )


def beam_search_partitions(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    experts: Sequence[str],
    node_score_rows: Mapping[str, Sequence[tuple[str, float]]],
    node_weights: Mapping[str, float],
    beam_size: int,
    max_regions: int,
) -> tuple[PartitionResult, ...]:
    if not nodes or not experts:
        return ()
    node_to_idx = {node_id: idx for idx, node_id in enumerate(nodes)}
    edge_indices = [(node_to_idx[left], node_to_idx[right]) for left, right in edges]
    expert_to_idx = {expert_id: idx for idx, expert_id in enumerate(experts)}
    score_matrix = np.zeros((len(nodes), len(experts)), dtype=np.float64)
    for node_idx, node_id in enumerate(nodes):
        for expert_id, score in node_score_rows.get(node_id, ()):
            expert_idx = expert_to_idx.get(str(expert_id))
            if expert_idx is not None:
                score_matrix[node_idx, expert_idx] = float(score)
    weights = np.asarray(
        [max(0.0, float(node_weights.get(node_id, 1.0))) for node_id in nodes],
        dtype=np.float64,
    )
    weighted_scores = score_matrix * weights[:, None]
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
    best_by_k = [evaluate(0)]
    region_limit = min(max_regions, len(nodes), len(experts))
    for _k in range(2, region_limit + 1):
        expanded: set[int] = set()
        for mask in current_masks:
            for edge_idx in range(len(edges)):
                edge_bit = 1 << edge_idx
                if not mask & edge_bit:
                    expanded.add(mask | edge_bit)
        if not expanded:
            break
        ranked = sorted(
            (evaluate(mask) for mask in expanded),
            key=lambda item: (-item.objective, item.cut_mask),
        )
        current_masks = [item.cut_mask for item in ranked[:beam_size]]
        best_by_k.append(ranked[0])
    return tuple(best_by_k)


def choose_for_lambda(result: TaskSearchResult, penalty: float) -> PartitionResult:
    return max(
        result.by_k,
        key=lambda item: (
            item.objective - penalty * item.k,
            item.objective,
            -item.k,
            -item.cut_mask,
        ),
    )


def load_role_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["paper_id"])].append(row)
    return dict(rows)


def candidate_ids_from_split(path: Path, iter_jsonl: Any, extract_author_ids: Any) -> list[str]:
    return sorted(
        {
            str(author_id)
            for row in iter_jsonl(path)
            for author_id in extract_author_ids(row)
        }
    )


def override_role_paths(base: Any, role_dir: Path, Stage1Paths: Any) -> Any:
    return Stage1Paths(
        sample_jsonl=base.sample_jsonl,
        role_descriptions_jsonl=role_dir / "stage1_task_node_role_descriptions.jsonl",
        role_ids_tsv=role_dir / "role_description_embedding_ids.tsv",
        role_embeddings_npy=role_dir / "role_description_embeddings.npy",
        history_author_papers_tsv=base.history_author_papers_tsv,
        history_ids_tsv=base.history_ids_tsv,
        history_embeddings_npy=base.history_embeddings_npy,
        history_paper_fos_weights_tsv=base.history_paper_fos_weights_tsv,
        expert_profile_dir=base.expert_profile_dir,
        fos_map_tsv=base.fos_map_tsv,
    )


def score_rankings(
    task: Any,
    assigner: Any,
    top_m: int,
    top_indices: Any,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    for role_id, node_id in zip(task.role_record_ids, task.node_ids):
        query = assigner.role_query(role_id)
        cols, matrix = (
            assigner.root_author_matrix()
            if node_id == "__root__"
            else assigner.node_author_matrix(node_id)
        )
        if len(cols) == 0:
            rankings[node_id] = []
            continue
        scores = matrix @ query
        selected = top_indices(scores, min(top_m, len(scores)))
        rankings[node_id] = [
            (
                assigner.author_ids[int(cols[int(idx)])],
                float(scores[int(idx)]),
            )
            for idx in selected
        ]
    return rankings


def search_split(
    *,
    split_name: str,
    paths: Any,
    checkpoint: Path,
    taxonomy_edges: Path,
    candidate_top_m: int,
    beam_size: int,
    max_regions: int,
    max_papers: int,
    progress_every: int,
    device_name: str,
    imports: Mapping[str, Any],
) -> dict[str, list[TaskSearchResult]]:
    candidate_ids = candidate_ids_from_split(
        paths.sample_jsonl,
        imports["iter_jsonl"],
        imports["extract_author_ids"],
    )
    dataset = imports["Stage1Dataset"](
        paths,
        # Load the complete split before applying the debug limit.  The
        # node-conditioned profile loader materializes only node ids needed by
        # the loaded tasks, while the candidate pool is split-wide; limiting
        # here would therefore make otherwise valid candidates look profileless.
        max_papers=0,
        node_link_mode="minimal_tree",
        node_weight_mode="unweighted",
        expert_profile_mode="node_conditioned",
        taxonomy_edges=taxonomy_edges,
        candidate_author_ids=candidate_ids,
    )
    tasks = dataset.tasks[:max_papers] if max_papers > 0 else dataset.tasks
    device = torch.device(device_name)
    model = imports["load_model"](checkpoint, dataset.input_dim, device)
    aligned_assigner = imports["ProjectedTaxonomyAssigner"](
        imports["TrainedTopMUnionEvaluator"](dataset, model, device)
    )
    raw_assigner = imports["UntrainedTaxonomyAssigner"](
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode="unweighted",
        ancestor_resolver=imports["MinimalTreeResolver"](
            imports["load_child_to_parents"](taxonomy_edges)
        ),
        include_root_node=False,
        root_queries=None,
        candidate_author_ids=candidate_ids,
        expert_profile_mode="node_conditioned",
    )
    role_rows_by_paper = load_role_rows(paths.role_descriptions_jsonl)
    variants = {"raw_so": raw_assigner, "aligned_so": aligned_assigner}
    results: dict[str, list[TaskSearchResult]] = {key: [] for key in variants}
    for task_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = imports["tree_nodes_and_edges"](task, role_rows)
        node_weights = {
            node_id: max(
                0.0,
                float(row_by_node.get(node_id, {}).get("node_weight", 1.0)),
            )
            for node_id in nodes
        }
        direct_node_ids = frozenset(
            node_id
            for node_id in nodes
            if node_id != "__root__"
            and bool(row_by_node.get(node_id, {}).get("is_direct"))
        )
        for variant, assigner in variants.items():
            started = time.perf_counter()
            rankings = score_rankings(
                task,
                assigner,
                candidate_top_m,
                imports["top_indices"],
            )
            candidates = sorted(
                {
                    str(expert_id)
                    for ranking in rankings.values()
                    for expert_id, _score in ranking
                }
            )
            by_k = beam_search_partitions(
                nodes=nodes,
                edges=edges,
                experts=candidates,
                node_score_rows=rankings,
                node_weights=node_weights,
                beam_size=beam_size,
                max_regions=max_regions,
            )
            if not by_k:
                raise ValueError(f"{split_name}:{variant}:{task.paper_id} has no valid partition")
            results[variant].append(
                TaskSearchResult(
                    paper_id=task.paper_id,
                    gold=tuple(task.author_ids),
                    nodes=tuple(nodes),
                    direct_node_ids=direct_node_ids,
                    node_weights=node_weights,
                    by_k=by_k,
                    runtime_seconds=time.perf_counter() - started,
                    candidate_pool_size=len(candidates),
                )
            )
        if progress_every > 0 and (
            task_idx == 1
            or task_idx % progress_every == 0
            or task_idx == len(tasks)
        ):
            print(
                json.dumps(
                    {
                        "split": split_name,
                        "task": task_idx,
                        "tasks": len(tasks),
                        "paper_id": task.paper_id,
                        "nodes": len(nodes),
                        "raw_candidates": results["raw_so"][-1].candidate_pool_size,
                        "aligned_candidates": results["aligned_so"][-1].candidate_pool_size,
                    }
                ),
                flush=True,
            )
    return results


def tune_lambda(
    results: Sequence[TaskSearchResult],
    penalties: Sequence[float],
) -> tuple[float, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for penalty in penalties:
        metrics = []
        predicted_sizes = []
        objective_values = []
        for result in results:
            selected = choose_for_lambda(result, penalty)
            metrics.append(task_exact_metrics(selected.owners, result.gold))
            predicted_sizes.append(selected.k)
            objective_values.append(selected.objective)
        rows.append(
            {
                "lambda": penalty,
                "tasks": len(results),
                "macro_exact_f1": float(np.mean([row["f1"] for row in metrics])),
                "size_mae": float(np.mean([row["size_error"] for row in metrics])),
                "mean_predicted_size": float(np.mean(predicted_sizes)),
                "mean_assignment_objective": float(np.mean(objective_values)),
            }
        )
    best = max(
        rows,
        key=lambda row: (
            float(row["macro_exact_f1"]),
            -float(row["size_mae"]),
            -float(row["lambda"]),
        ),
    )
    return float(best["lambda"]), rows


def normalized_population_cv(loads: Sequence[float]) -> float:
    if len(loads) <= 1:
        return 0.0
    values = np.asarray(loads, dtype=np.float64)
    mean = float(values.mean())
    if mean <= 0.0:
        return 0.0
    return min(
        1.0,
        max(0.0, float(values.std(ddof=0) / mean / math.sqrt(len(values) - 1))),
    )


def task_direct_rmi(
    task_nodes: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    owner_by_node: Mapping[str, str],
) -> float:
    team = dedupe(roster)
    if len(team) <= 1:
        return 0.0
    loads: dict[str, float] = defaultdict(float)
    for node in task_nodes:
        node_id = str(node["node_id"])
        if not bool(node.get("is_direct")):
            continue
        owner = owner_by_node.get(node_id)
        if owner in team:
            loads[str(owner)] += float(node.get("node_weight") or 1.0)
    return normalized_population_cv([loads[expert_id] for expert_id in team])


def write_selected_outputs(
    *,
    directory: Path,
    variant: str,
    penalty: float,
    results: Sequence[TaskSearchResult],
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    prediction_rows = []
    region_rows = []
    task_rows = []
    for result in results:
        selected = choose_for_lambda(result, penalty)
        roster = dedupe(selected.owners)
        exact = task_exact_metrics(roster, result.gold)
        prediction_rows.append(
            {
                "paper_id": result.paper_id,
                "method": variant,
                "predictions": roster,
                "predicted_author_ids": roster,
                "ground_truth": list(result.gold),
                "lambda": penalty,
                "assignment_objective": selected.objective,
            }
        )
        for region_idx, (region, owner, owner_score) in enumerate(
            zip(selected.regions, selected.owners, selected.owner_scores)
        ):
            region_rows.append(
                {
                    "paper_id": result.paper_id,
                    "region_idx": region_idx,
                    "assigned_author_id": owner,
                    "region_score": owner_score,
                    "node_ids": ",".join(region),
                }
            )
        task_rows.append(
            {
                "paper_id": result.paper_id,
                "gold_team_size": len(result.gold),
                "pred_team_size": len(roster),
                "exact_precision": exact["precision"],
                "exact_recall": exact["recall"],
                "exact_f1": exact["f1"],
                "size_error": exact["size_error"],
                "assignment_objective": selected.objective,
                "candidate_pool_size": result.candidate_pool_size,
                "runtime_seconds": result.runtime_seconds,
            }
        )
    write_jsonl(directory / "native_size_predictions.jsonl", prediction_rows)
    write_tsv(directory / "region_assignments.tsv", region_rows)
    write_tsv(directory / "task_metrics.tsv", task_rows)
    return {
        "tasks": len(results),
        "macro_exact_f1_percent": 100.0
        * float(np.mean([float(row["exact_f1"]) for row in task_rows])),
        "size_mae": float(np.mean([float(row["size_error"]) for row in task_rows])),
        "mean_predicted_size": float(
            np.mean([int(row["pred_team_size"]) for row in task_rows])
        ),
        "mean_runtime_seconds": float(
            np.mean([float(row["runtime_seconds"]) for row in task_rows])
        ),
    }


def evaluate_final_outputs(
    *,
    kdd_root: Path,
    output_dirs: Mapping[str, Path],
) -> dict[str, dict[str, float]]:
    from scripts.evaluate_structured_quality_assignments import (  # type: ignore
        MethodInput,
        build_authority,
        dataset_paths,
        evaluate_method,
        load_task_nodes,
        load_taxaresp_assignments,
    )
    from src.citegraph_soft_f1 import evaluate_task, load_membership  # type: ignore

    paths = dataset_paths()["dblp"]
    order, task_nodes = load_task_nodes(paths.role_records_jsonl)
    authority, _audit = build_authority(paths, task_nodes)
    membership = load_membership(
        kdd_root
        / "outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv"
    )
    summary: dict[str, dict[str, float]] = {}
    for variant, directory in output_dirs.items():
        structured, _per_task, _assignment_audit = evaluate_method(
            MethodInput("dblp", variant, directory, "taxaresp"),
            order,
            task_nodes,
            authority,
        )
        assignments, _ = load_taxaresp_assignments(directory, task_nodes)
        prediction_rows = {
            str(row["paper_id"]): row
            for row in read_jsonl(directory / "native_size_predictions.jsonl")
        }
        exact_f1_values = []
        citegraph_f1_values = []
        size_errors = []
        direct_rmi_values = []
        for paper_id in order:
            roster, owner_by_node = assignments[paper_id]
            prediction_row = prediction_rows[paper_id]
            gold = dedupe(prediction_row.get("ground_truth") or [])
            exact = task_exact_metrics(roster, gold)
            soft = evaluate_task(roster, gold, membership)
            exact_f1_values.append(exact["f1"])
            citegraph_f1_values.append(float(soft["citegraph_soft_f1"]))
            size_errors.append(exact["size_error"])
            direct_rmi_values.append(
                task_direct_rmi(task_nodes[paper_id], roster, owner_by_node)
            )
        summary[variant] = {
            "exact_f1_percent": 100.0 * float(np.mean(exact_f1_values)),
            "citegraph_soft_f1_percent": 100.0 * float(np.mean(citegraph_f1_values)),
            "size_mae": float(np.mean(size_errors)),
            "functional_coverage_percent": 100.0
            * float(structured["functional_coverage"]),
            "owner_fit_percent": 100.0 * float(structured["owner_fit"]),
            "direct_rmi_percent": 100.0 * float(np.mean(direct_rmi_values)),
        }
    return summary


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    args = parse_args()
    if args.candidate_top_m < 1 or args.beam_size < 1 or args.max_regions < 1:
        raise SystemExit("candidate-top-m, beam-size, and max-regions must be positive")
    penalties = sorted(
        {float(value) for value in args.lambda_grid.split(",") if value.strip()}
    )
    if not penalties or any(value < 0.0 for value in penalties):
        raise SystemExit("--lambda-grid must contain non-negative values")
    kdd_root = args.kdd_root.resolve()
    out_dir = args.out_dir.resolve()
    checkpoint = args.stage1_checkpoint.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(kdd_root) not in sys.path:
        sys.path.insert(0, str(kdd_root))
    os.chdir(kdd_root)

    from scripts.evaluate_stage1_trained_topm_union import (  # type: ignore
        TrainedTopMUnionEvaluator,
        load_model,
    )
    from scripts.evaluate_stage2_cut_classifier_official import (  # type: ignore
        ProjectedTaxonomyAssigner,
    )
    from scripts.evaluate_taxaresp_gain_dist_cut_official import (  # type: ignore
        top_indices,
        tree_nodes_and_edges,
    )
    from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # type: ignore
        MinimalTreeResolver,
        UntrainedTaxonomyAssigner,
        load_child_to_parents,
    )
    from scripts.train_stage1 import (  # type: ignore
        canonical_dev_paths,
        canonical_official_test_paths,
    )
    from src.stage1_smoke_training import (  # type: ignore
        Stage1Dataset,
        Stage1Paths,
        extract_author_ids,
        iter_jsonl,
    )

    imports = {
        "TrainedTopMUnionEvaluator": TrainedTopMUnionEvaluator,
        "load_model": load_model,
        "ProjectedTaxonomyAssigner": ProjectedTaxonomyAssigner,
        "top_indices": top_indices,
        "tree_nodes_and_edges": tree_nodes_and_edges,
        "MinimalTreeResolver": MinimalTreeResolver,
        "UntrainedTaxonomyAssigner": UntrainedTaxonomyAssigner,
        "load_child_to_parents": load_child_to_parents,
        "Stage1Dataset": Stage1Dataset,
        "extract_author_ids": extract_author_ids,
        "iter_jsonl": iter_jsonl,
    }
    taxonomy_edges = (kdd_root.parent / "data/dblp/13.FieldOfStudyChildren.nt").resolve()
    dev_paths = override_role_paths(
        canonical_dev_paths(),
        kdd_root
        / "outputs/expanded_fos_role_descriptions_minimal_tree_dev_500_v3_retrieval_gpt5mini",
        Stage1Paths,
    )
    test_paths = override_role_paths(
        canonical_official_test_paths(),
        kdd_root
        / "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini",
        Stage1Paths,
    )
    for paths in (dev_paths, test_paths):
        for field, value in asdict(paths).items():
            if not Path(value).exists():
                raise FileNotFoundError(f"missing {field}: {value}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    dev = search_split(
        split_name="dev2018",
        paths=dev_paths,
        checkpoint=checkpoint,
        taxonomy_edges=taxonomy_edges,
        candidate_top_m=args.candidate_top_m,
        beam_size=args.beam_size,
        max_regions=args.max_regions,
        max_papers=args.max_papers,
        progress_every=args.progress_every,
        device_name=args.device,
        imports=imports,
    )
    selected_lambdas: dict[str, float] = {}
    for variant, results in dev.items():
        selected, grid_rows = tune_lambda(results, penalties)
        selected_lambdas[variant] = selected
        write_tsv(
            out_dir / f"{variant}_validation_lambda_grid.tsv",
            [{"variant": variant, "selected": int(row["lambda"] == selected), **row} for row in grid_rows],
        )
        print(f"selected_lambda {variant}={selected}", flush=True)

    test = search_split(
        split_name="test2019",
        paths=test_paths,
        checkpoint=checkpoint,
        taxonomy_edges=taxonomy_edges,
        candidate_top_m=args.candidate_top_m,
        beam_size=args.beam_size,
        max_regions=args.max_regions,
        max_papers=args.max_papers,
        progress_every=args.progress_every,
        device_name=args.device,
        imports=imports,
    )
    output_dirs: dict[str, Path] = {}
    preliminary: dict[str, Any] = {}
    for variant, results in test.items():
        directory = out_dir / variant
        output_dirs[variant] = directory
        preliminary[variant] = write_selected_outputs(
            directory=directory,
            variant=variant,
            penalty=selected_lambdas[variant],
            results=results,
        )

    if args.max_papers == 0:
        final_metrics = evaluate_final_outputs(
            kdd_root=kdd_root,
            output_dirs=output_dirs,
        )
    else:
        final_metrics = {
            variant: {
                "exact_f1_percent": float(values["macro_exact_f1_percent"]),
                "size_mae": float(values["size_mae"]),
            }
            for variant, values in preliminary.items()
        }
    summary_rows = [
        {
            "method": "Raw-SO" if variant == "raw_so" else "Aligned-SO",
            "lambda": selected_lambdas[variant],
            **metrics,
            "mean_predicted_size": preliminary[variant]["mean_predicted_size"],
            "mean_runtime_seconds": preliminary[variant]["mean_runtime_seconds"],
        }
        for variant, metrics in final_metrics.items()
    ]
    write_tsv(out_dir / "x05_summary.tsv", summary_rows)
    run_config = {
        "dataset": "DBLP",
        "dev_split": "2018 paper-disjoint validation, 500 tasks",
        "test_split": "formal 2019 hist>=5, 500 tasks",
        "candidate_pool": "split-level union of recorded members",
        "candidate_top_m": args.candidate_top_m,
        "beam_size": args.beam_size,
        "max_regions": args.max_regions,
        "lambda_grid": penalties,
        "lambda_selection": "maximize dev macro Exact F1; break ties by lower Size MAE, then lower lambda",
        "objective": "normalized node-weighted retrieval score minus lambda times connected-region count",
        "partition_constraint": "each region connected in the task tree",
        "owner_constraint": "Hungarian injective region-owner assignment",
        "score_spaces": {
            "raw_so": "frozen raw role/history embedding cosine",
            "aligned_so": "Stage-1 projected cosine",
        },
        "stage1_checkpoint": str(checkpoint),
        "device": args.device,
        "max_papers": args.max_papers,
        "selected_lambdas": selected_lambdas,
        "summary": summary_rows,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
