#!/usr/bin/env python3
"""Compute DBLP X04 partition controls or end-to-end partition effects.

In fixed mode, either the TaxaResp roster or the ground-truth roster and its
size K are held fixed.  In end-to-end mode, only TaxaResp's predicted K is held
fixed: every candidate connected partition reselects its own roster from the
full Top-M union and assigns one unique owner per region with the main TaxaResp
Hungarian decoder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


HERE = Path(__file__).resolve().parents[2]
KDD_ROOT = HERE.parent / "expert_finding/OpeNTF/kdd"
SOURCE_DIR = KDD_ROOT / (
    "outputs/stage2_training/"
    "hybrid_tree_clean_seed13_v6_epoch3_projected_assignment_"
    "official_topm20_table_metrics"
)
STRUCTURED_EVALUATOR = (
    KDD_ROOT / "scripts/evaluate_structured_quality_assignments.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "outputs/x04_partition_controls",
    )
    parser.add_argument(
        "--roster-mode",
        choices=("fixed", "end-to-end"),
        default="fixed",
    )
    parser.add_argument(
        "--fixed-roster-source",
        choices=("taxaresp", "ground-truth"),
        default="taxaresp",
        help=(
            "Roster held fixed in fixed mode. Ground-truth mode forces every "
            "partition, including the learned boundary scores, to the gold K."
        ),
    )
    parser.add_argument(
        "--end-to-end-k-source",
        choices=("taxaresp", "ground-truth"),
        default="taxaresp",
        help="Team-size source in end-to-end mode.",
    )
    parser.add_argument(
        "--score-cache",
        type=Path,
        default=None,
        help="Optional shared aligned-score cache path.",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--rebuild-score-cache", action="store_true")
    return parser.parse_args()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def stable_seed(*parts: object) -> int:
    payload = "\t".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def resolve_kdd_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (KDD_ROOT / path).resolve()


def load_role_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        output[str(row["paper_id"])].append(row)
    return dict(output)


def load_rosters(path: Path) -> dict[str, list[str]]:
    return {
        str(row["paper_id"]): dedupe(row.get("predictions") or [])
        for row in read_jsonl(path)
    }


def load_learned_regions(path: Path) -> dict[str, list[list[str]]]:
    rows: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            nodes = [
                value
                for value in str(row.get("node_ids") or "").split(",")
                if value
            ]
            rows[str(row["paper_id"])].append((int(row["region_idx"]), nodes))
    return {
        paper_id: [nodes for _, nodes in sorted(items)]
        for paper_id, items in rows.items()
    }


def load_boundary_scores(
    path: Path,
) -> dict[str, dict[tuple[str, str], float]]:
    output: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            paper_id = str(row["paper_id"])
            edge = (str(row["parent_node_id"]), str(row["child_node_id"]))
            output[paper_id][edge] = float(row["pred_score"])
    return dict(output)


def learned_partition_at_k(
    *,
    paper_id: str,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    k: int,
    scores: Mapping[tuple[str, str], float],
) -> list[list[str]]:
    if k < 1 or k > len(nodes):
        raise ValueError(f"{paper_id}: invalid K={k} for {len(nodes)} nodes")
    missing = [edge for edge in edges if edge not in scores]
    if missing:
        raise ValueError(f"{paper_id}: missing boundary scores for {missing[:3]}")
    cut_indices = sorted(
        sorted(
            range(len(edges)),
            key=lambda index: (-scores[edges[index]], index),
        )[: k - 1]
    )
    return partition_from_cut_indices(
        nodes,
        tree_adjacency(nodes, edges),
        cut_indices,
    )


def tree_adjacency(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> dict[str, list[tuple[str, int]]]:
    adjacency = {str(node): [] for node in nodes}
    for edge_index, (parent, child) in enumerate(edges):
        adjacency[parent].append((child, edge_index))
        adjacency[child].append((parent, edge_index))
    return adjacency


def partition_from_cut_indices(
    nodes: Sequence[str],
    adjacency: Mapping[str, Sequence[tuple[str, int]]],
    cut_indices: Sequence[int],
) -> list[list[str]]:
    cut_mask = 0
    for edge_index in cut_indices:
        cut_mask |= 1 << int(edge_index)
    seen: set[str] = set()
    regions: list[list[str]] = []
    for start in nodes:
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        region: list[str] = []
        while stack:
            current = stack.pop()
            region.append(current)
            for neighbor, edge_index in adjacency[current]:
                if cut_mask & (1 << edge_index) or neighbor in seen:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        regions.append(region)
    return regions


def node_depths(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> dict[str, int]:
    children: dict[str, list[str]] = defaultdict(list)
    child_nodes = set()
    for parent, child in edges:
        children[parent].append(child)
        child_nodes.add(child)
    roots = [node for node in nodes if node not in child_nodes]
    if len(roots) != 1:
        raise ValueError(f"Expected one task-tree root, found {roots}")
    depths = {roots[0]: 0}
    stack = [roots[0]]
    while stack:
        parent = stack.pop()
        for child in children.get(parent, []):
            depths[child] = depths[parent] + 1
            stack.append(child)
    if set(depths) != set(nodes):
        raise ValueError("Task tree is disconnected")
    return depths


def update_reservoir(
    samples: list[tuple[int, ...]],
    item: tuple[int, ...],
    count: int,
    limit: int,
    rng: random.Random,
) -> None:
    if len(samples) < limit:
        samples.append(item)
        return
    selected = rng.randrange(count)
    if selected < limit:
        samples[selected] = item


def complete_samples(
    samples: Sequence[tuple[int, ...]],
    repeats: int,
    rng: random.Random,
) -> list[tuple[int, ...]]:
    if not samples:
        raise ValueError("No optimal cut sets were found")
    output = list(samples)
    while len(output) < repeats:
        output.append(samples[rng.randrange(len(samples))])
    rng.shuffle(output)
    return output[:repeats]


def sample_structural_optima(
    *,
    paper_id: str,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    k: int,
    repeats: int,
    seed: int,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], dict[str, Any]]:
    if k < 1 or k > len(nodes):
        raise ValueError(f"{paper_id}: invalid K={k} for {len(nodes)} nodes")
    cut_count = k - 1
    adjacency = tree_adjacency(nodes, edges)
    depths = node_depths(nodes, edges)
    edge_depths = [depths[child] for _, child in edges]
    nonroot_count = sum(node != "__root__" for node in nodes)

    equal_rng = random.Random(stable_seed(seed, paper_id, "equal-optima"))
    depth_rng = random.Random(stable_seed(seed, paper_id, "depth-optima"))
    equal_best: int | None = None
    depth_best: int | None = None
    equal_count = 0
    depth_count = 0
    equal_samples: list[tuple[int, ...]] = []
    depth_samples: list[tuple[int, ...]] = []

    for combination in itertools.combinations(range(len(edges)), cut_count):
        regions = partition_from_cut_indices(nodes, adjacency, combination)
        if len(regions) != k:
            raise AssertionError("Cutting K-1 tree edges did not produce K regions")
        # Integer-scaled squared deviation from N/K avoids floating comparison.
        equal_cost = sum(
            (
                k * sum(node != "__root__" for node in region)
                - nonroot_count
            )
            ** 2
            for region in regions
        )
        depth_cost = sum(edge_depths[index] for index in combination)

        if equal_best is None or equal_cost < equal_best:
            equal_best = equal_cost
            equal_count = 1
            equal_samples = [combination]
        elif equal_cost == equal_best:
            equal_count += 1
            update_reservoir(
                equal_samples,
                combination,
                equal_count,
                repeats,
                equal_rng,
            )

        if depth_best is None or depth_cost < depth_best:
            depth_best = depth_cost
            depth_count = 1
            depth_samples = [combination]
        elif depth_cost == depth_best:
            depth_count += 1
            update_reservoir(
                depth_samples,
                combination,
                depth_count,
                repeats,
                depth_rng,
            )

    equal_samples = complete_samples(equal_samples, repeats, equal_rng)
    depth_samples = complete_samples(depth_samples, repeats, depth_rng)
    return equal_samples, depth_samples, {
        "paper_id": paper_id,
        "nodes_including_root": len(nodes),
        "nonroot_nodes": nonroot_count,
        "k": k,
        "candidate_cut_sets": math.comb(len(edges), cut_count),
        "equal_size_min_cost": equal_best,
        "equal_size_optimum_count": equal_count,
        "shallow_depth_min_cost": depth_best,
        "shallow_depth_optimum_count": depth_count,
    }


def random_cut_samples(
    *,
    paper_id: str,
    edge_count: int,
    k: int,
    repeats: int,
    seed: int,
) -> list[tuple[int, ...]]:
    output = []
    for repeat in range(repeats):
        rng = random.Random(stable_seed(seed, paper_id, "random", repeat))
        output.append(tuple(sorted(rng.sample(range(edge_count), k - 1))))
    return output


def normalized_population_cv(loads: Sequence[float]) -> float:
    if len(loads) <= 1:
        return 0.0
    values = np.asarray(loads, dtype=np.float64)
    mean = float(np.mean(values))
    if mean <= 0.0:
        return 0.0
    return min(
        1.0,
        max(0.0, float(np.std(values, ddof=0) / mean / math.sqrt(len(loads) - 1))),
    )


def task_metrics(
    *,
    evaluator: Any,
    nodes: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    node_to_owner: Mapping[str, str],
    authority: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    weights = {
        str(node["node_id"]): float(node.get("node_weight") or 1.0)
        for node in nodes
    }
    structured = evaluator.task_metrics(
        nodes,
        roster,
        node_to_owner,
        authority,
    )
    direct_loads = {str(expert_id): 0.0 for expert_id in roster}
    for node in nodes:
        if not bool(node.get("is_direct")):
            continue
        node_id = str(node["node_id"])
        owner = node_to_owner.get(node_id)
        if owner is not None:
            direct_loads[str(owner)] += weights[node_id]
    direct_rmi = normalized_population_cv(
        [direct_loads[str(expert_id)] for expert_id in roster]
    )
    return {
        "functional_coverage": float(structured["functional_coverage"]),
        "owner_fit": float(structured["owner_fit"]),
        "expertise_diversity": float(structured["expertise_diversity"]),
        "all_node_load_imbalance": float(structured["load_imbalance"]),
        "direct_rmi": direct_rmi,
    }


def exact_f1(prediction: Sequence[str], gold: Sequence[str]) -> float:
    predicted = set(dedupe(prediction))
    target = set(dedupe(gold))
    if not predicted or not target:
        return 0.0
    hits = len(predicted & target)
    precision = hits / len(predicted)
    recall = hits / len(target)
    return 2.0 * precision * recall / (precision + recall) if hits else 0.0


def assign_partition(
    *,
    regions: Sequence[Sequence[str]],
    candidate_pool: Sequence[str],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    score_regions: Any,
    assign_region_owners: Any,
) -> tuple[dict[str, str], list[tuple[int, str, float]]]:
    region_scores = score_regions(regions, rankings, candidate_pool)
    selected = assign_region_owners(region_scores)
    if len(selected) != len(regions):
        raise ValueError(
            "Hungarian assignment did not produce one unique owner per region"
        )
    node_to_owner: dict[str, str] = {}
    for region_index, owner, _ in selected:
        for node_id in regions[region_index]:
            if node_id != "__root__":
                node_to_owner[str(node_id)] = str(owner)
    return node_to_owner, selected


def load_or_compute_rankings(
    *,
    cache_path: Path,
    tasks: Sequence[Any],
    assigner: Any,
    node_rankings: Any,
    top_m: int,
    rebuild: bool,
    progress_every: int,
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    if cache_path.is_file() and not rebuild:
        output = {}
        for row in read_jsonl(cache_path):
            output[str(row["paper_id"])] = {
                str(node_id): [
                    (str(expert_id), float(score))
                    for expert_id, score in ranking
                ]
                for node_id, ranking in row["rankings"].items()
            }
        if len(output) != len(tasks):
            raise ValueError("Aligned-score cache task count mismatch")
        print(f"loaded_score_cache={cache_path}", flush=True)
        return output

    rows = []
    output = {}
    for index, task in enumerate(tasks, start=1):
        rankings, _ = node_rankings(task, assigner, top_m)
        output[str(task.paper_id)] = rankings
        rows.append(
            {
                "paper_id": str(task.paper_id),
                "rankings": {
                    node_id: [[expert_id, score] for expert_id, score in ranking]
                    for node_id, ranking in rankings.items()
                },
            }
        )
        if progress_every and (
            index % progress_every == 0 or index == len(tasks)
        ):
            print(f"score_progress={index}/{len(tasks)}", flush=True)
    write_jsonl(cache_path, rows)
    print(f"wrote_score_cache={cache_path}", flush=True)
    return output


def summarize_repeats(
    method: str,
    exact_f1_values: np.ndarray,
    assignment_score: np.ndarray,
    functional_coverage: np.ndarray,
    owner_fit: np.ndarray,
    expertise_diversity: np.ndarray,
    all_node_load_imbalance: np.ndarray,
    direct_rmi: np.ndarray,
) -> dict[str, Any]:
    exact_task_macro = exact_f1_values.mean(axis=1) * 100.0
    assignment_task_macro = assignment_score.mean(axis=1)
    func_task_macro = functional_coverage.mean(axis=1) * 100.0
    owner_task_macro = owner_fit.mean(axis=1) * 100.0
    expertise_task_macro = expertise_diversity.mean(axis=1) * 100.0
    load_task_macro = all_node_load_imbalance.mean(axis=1) * 100.0
    rmi_task_macro = direct_rmi.mean(axis=1) * 100.0
    ddof = 1 if len(owner_task_macro) > 1 else 0
    return {
        "method": method,
        "repeats": int(len(owner_task_macro)),
        "exact_f1_mean_percent": float(exact_task_macro.mean()),
        "exact_f1_std_percent": float(exact_task_macro.std(ddof=ddof)),
        "assignment_score_mean": float(assignment_task_macro.mean()),
        "assignment_score_std": float(assignment_task_macro.std(ddof=ddof)),
        "functional_coverage_mean_percent": float(func_task_macro.mean()),
        "functional_coverage_std_percent": float(func_task_macro.std(ddof=ddof)),
        "owner_fit_mean_percent": float(owner_task_macro.mean()),
        "owner_fit_std_percent": float(owner_task_macro.std(ddof=ddof)),
        "expertise_diversity_mean_percent": float(expertise_task_macro.mean()),
        "expertise_diversity_std_percent": float(expertise_task_macro.std(ddof=ddof)),
        "direct_rmi_mean_percent": float(rmi_task_macro.mean()),
        "direct_rmi_std_percent": float(rmi_task_macro.std(ddof=ddof)),
        "all_node_load_imbalance_mean_percent": float(load_task_macro.mean()),
        "all_node_load_imbalance_std_percent": float(load_task_macro.std(ddof=ddof)),
        "resp_conn_percent": 100.0,
        "human_region_validity": None,
    }


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    if args.roster_mode == "end-to-end" and args.fixed_roster_source != "taxaresp":
        raise SystemExit(
            "--fixed-roster-source applies only to --roster-mode fixed"
        )
    if args.roster_mode == "fixed" and args.end_to_end_k_source != "taxaresp":
        raise SystemExit(
            "--end-to-end-k-source applies only to --roster-mode end-to-end"
        )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(KDD_ROOT))
    from scripts.evaluate_stage1_full_node_assignment import load_model
    from scripts.evaluate_stage1_trained_topm_union import TrainedTopMUnionEvaluator
    from scripts.evaluate_stage2_cut_classifier_official import (
        ProjectedTaxonomyAssigner,
    )
    from scripts.evaluate_taxaresp_gain_dist_cut_official import (
        assign_region_owners,
        node_rankings,
        score_regions,
        tree_nodes_and_edges,
    )
    from src.stage1_smoke_training import Stage1Dataset, Stage1Paths

    evaluator = load_module("x04_partition_structured_eval", STRUCTURED_EVALUATOR)
    source_config = json.loads(
        (SOURCE_DIR / "run_config.json").read_text(encoding="utf-8")
    )
    source_paths = source_config["paths"]
    paths = Stage1Paths(
        sample_jsonl=resolve_kdd_path(source_paths["sample_jsonl"]),
        role_descriptions_jsonl=resolve_kdd_path(
            source_paths["role_descriptions_jsonl"]
        ),
        role_ids_tsv=resolve_kdd_path(source_paths["role_ids_tsv"]),
        role_embeddings_npy=resolve_kdd_path(source_paths["role_embeddings_npy"]),
        history_author_papers_tsv=resolve_kdd_path(
            source_paths["history_author_papers_tsv"]
        ),
        history_ids_tsv=resolve_kdd_path(source_paths["history_ids_tsv"]),
        history_embeddings_npy=resolve_kdd_path(
            source_paths["history_embeddings_npy"]
        ),
        history_paper_fos_weights_tsv=resolve_kdd_path(
            source_paths["history_paper_fos_weights_tsv"]
        ),
        expert_profile_dir=resolve_kdd_path(source_paths["expert_profile_dir"]),
        fos_map_tsv=resolve_kdd_path(source_paths["fos_map_tsv"]),
    )
    taxonomy_edges = resolve_kdd_path(source_config["taxonomy_edges"])
    stage1_checkpoint = resolve_kdd_path(source_config["stage1_checkpoint"])
    top_m = int(source_config["candidate_top_m"])
    node_weight_mode = str(source_config["node_weight_mode"])
    expert_profile_mode = str(source_config["expert_profile_mode"])

    dataset = Stage1Dataset(
        paths,
        node_link_mode="minimal_tree",
        node_weight_mode=node_weight_mode,
        expert_profile_mode=expert_profile_mode,
        taxonomy_edges=taxonomy_edges,
    )
    device = torch.device(args.device)
    model = load_model(stage1_checkpoint, dataset.input_dim, device)
    assigner = ProjectedTaxonomyAssigner(
        TrainedTopMUnionEvaluator(dataset, model, device)
    )
    score_cache = (
        args.score_cache.resolve()
        if args.score_cache is not None
        else out_dir / "aligned_top20_rankings.jsonl"
    )
    rankings_by_paper = load_or_compute_rankings(
        cache_path=score_cache,
        tasks=dataset.tasks,
        assigner=assigner,
        node_rankings=node_rankings,
        top_m=top_m,
        rebuild=args.rebuild_score_cache,
        progress_every=args.progress_every,
    )

    role_rows_by_paper = load_role_rows(paths.role_descriptions_jsonl)
    taxaresp_rosters = load_rosters(
        SOURCE_DIR / "native_size_predictions.jsonl"
    )
    learned_regions = load_learned_regions(
        SOURCE_DIR / "raw_region_assignments.tsv"
    )
    boundary_scores = load_boundary_scores(SOURCE_DIR / "edge_predictions.tsv")

    base_eval_paths = evaluator.dataset_paths()["dblp"]
    eval_paths = replace(
        base_eval_paths,
        role_records_jsonl=paths.role_descriptions_jsonl,
    )
    eval_order, metric_nodes = evaluator.load_task_nodes(
        eval_paths.role_records_jsonl
    )
    authority, authority_audit = evaluator.build_authority(
        eval_paths, metric_nodes
    )
    task_by_paper = {str(task.paper_id): task for task in dataset.tasks}
    if (
        set(eval_order) != set(task_by_paper)
        or set(eval_order) != set(taxaresp_rosters)
        or set(eval_order) != set(boundary_scores)
    ):
        raise ValueError("Task sets differ across scores, rosters, and evaluator")

    use_ground_truth_k = (
        args.roster_mode == "fixed"
        and args.fixed_roster_source == "ground-truth"
    ) or (
        args.roster_mode == "end-to-end"
        and args.end_to_end_k_source == "ground-truth"
    )
    infeasible_tasks: list[dict[str, Any]] = []
    if use_ground_truth_k:
        feasible_order = []
        for paper_id in eval_order:
            task = task_by_paper[paper_id]
            nodes, _, _ = tree_nodes_and_edges(
                task,
                role_rows_by_paper[paper_id],
            )
            gold_k = len(dedupe(task.author_ids))
            if gold_k > len(nodes):
                infeasible_tasks.append(
                    {
                        "paper_id": paper_id,
                        "gold_k": gold_k,
                        "nodes_including_root": len(nodes),
                    }
                )
            else:
                feasible_order.append(paper_id)
        eval_order = feasible_order

    methods = (
        "Learned boundary",
        "Equal-node-count optimal",
        "Shallow-depth optimal",
        "Random connected",
    )
    repeat_counts = {
        "Learned boundary": 1,
        "Equal-node-count optimal": args.repeats,
        "Shallow-depth optimal": args.repeats,
        "Random connected": args.repeats,
    }
    metric_names = (
        "exact_f1",
        "assignment_score",
        "functional_coverage",
        "owner_fit",
        "expertise_diversity",
        "all_node_load_imbalance",
        "direct_rmi",
    )
    metric_values = {
        metric: {
            method: np.zeros(
                (repeat_counts[method], len(eval_order)), dtype=np.float64
            )
            for method in methods
        }
        for metric in metric_names
    }
    per_task_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    optimum_audit: list[dict[str, Any]] = []
    learned_roster_mismatches: list[str] = []

    for task_index, paper_id in enumerate(eval_order):
        task = task_by_paper[paper_id]
        role_rows = role_rows_by_paper[paper_id]
        nodes, edges, row_by_node = tree_nodes_and_edges(task, role_rows)
        if len(edges) != len(nodes) - 1:
            raise ValueError(f"{paper_id}: task structure is not a tree")
        predicted_roster = taxaresp_rosters[paper_id]
        reference_roster = (
            dedupe(task.author_ids)
            if args.fixed_roster_source == "ground-truth"
            else predicted_roster
        )
        k = (
            len(dedupe(task.author_ids))
            if use_ground_truth_k
            else len(predicted_roster)
        )
        learned_partition = (
            learned_partition_at_k(
                paper_id=paper_id,
                nodes=nodes,
                edges=edges,
                k=k,
                scores=boundary_scores[paper_id],
            )
            if use_ground_truth_k
            else learned_regions[paper_id]
        )
        if len(learned_partition) != k:
            raise ValueError(f"{paper_id}: learned region count differs from K")
        if set().union(*map(set, learned_partition)) != set(nodes):
            raise ValueError(f"{paper_id}: learned regions do not cover task tree")
        rankings = rankings_by_paper[paper_id]
        full_candidate_pool = sorted(
            {
                expert_id
                for ranking in rankings.values()
                for expert_id, _ in ranking
            }
        )
        adjacency = tree_adjacency(nodes, edges)
        equal_cuts, depth_cuts, audit = sample_structural_optima(
            paper_id=paper_id,
            nodes=nodes,
            edges=edges,
            k=k,
            repeats=args.repeats,
            seed=args.seed,
        )
        random_cuts = random_cut_samples(
            paper_id=paper_id,
            edge_count=len(edges),
            k=k,
            repeats=args.repeats,
            seed=args.seed,
        )
        optimum_audit.append(audit)

        partitions = {
            "Learned boundary": [learned_partition],
            "Equal-node-count optimal": [
                partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in equal_cuts
            ],
            "Shallow-depth optimal": [
                partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in depth_cuts
            ],
            "Random connected": [
                partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in random_cuts
            ],
        }

        for method in methods:
            for repeat, regions in enumerate(partitions[method]):
                candidate_pool = (
                    reference_roster
                    if args.roster_mode == "fixed"
                    else full_candidate_pool
                )
                node_to_owner, selected = assign_partition(
                    regions=regions,
                    candidate_pool=candidate_pool,
                    rankings=rankings,
                    score_regions=score_regions,
                    assign_region_owners=assign_region_owners,
                )
                if set(node_to_owner) != {
                    str(node["node_id"]) for node in metric_nodes[paper_id]
                }:
                    raise ValueError(f"{paper_id}: assignment misses non-root nodes")
                roster = (
                    reference_roster
                    if args.roster_mode == "fixed"
                    else [
                        owner
                        for _, owner, _ in sorted(
                            selected, key=lambda item: item[0]
                        )
                    ]
                )
                if (
                    args.roster_mode == "end-to-end"
                    and args.end_to_end_k_source == "taxaresp"
                    and method == "Learned boundary"
                    and repeat == 0
                    and set(roster) != set(reference_roster)
                ):
                    learned_roster_mismatches.append(paper_id)
                metrics = task_metrics(
                    evaluator=evaluator,
                    nodes=metric_nodes[paper_id],
                    roster=roster,
                    node_to_owner=node_to_owner,
                    authority=authority,
                )
                metrics["exact_f1"] = exact_f1(roster, task.author_ids)
                metrics["assignment_score"] = float(
                    sum(score for _, _, score in selected)
                )
                for metric in metric_names:
                    metric_values[metric][method][repeat, task_index] = metrics[
                        metric
                    ]
                per_task_rows.append(
                    {
                        "paper_id": paper_id,
                        "method": method,
                        "repeat": repeat,
                        "k": k,
                        "predicted_roster": ",".join(roster),
                        "gold_roster": ",".join(task.author_ids),
                        **metrics,
                    }
                )
                if repeat == 0:
                    owner_by_region = {
                        region_index: (owner, score)
                        for region_index, owner, score in selected
                    }
                    for region_index, region in enumerate(regions):
                        owner, score = owner_by_region[region_index]
                        annotation_rows.append(
                            {
                                "paper_id": paper_id,
                                "method": method,
                                "repeat": repeat,
                                "region_idx": region_index,
                                "assigned_owner": owner,
                                "region_score": score,
                                "node_ids": ",".join(region),
                                "node_names": " | ".join(
                                    str(
                                        row_by_node.get(node_id, {}).get(
                                            "node_name", node_id
                                        )
                                    )
                                    for node_id in region
                                ),
                            }
                        )

        if args.progress_every and (
            (task_index + 1) % args.progress_every == 0
            or task_index + 1 == len(eval_order)
        ):
            print(
                f"partition_progress={task_index + 1}/{len(eval_order)}",
                flush=True,
            )

    summary = [
        summarize_repeats(
            method,
            metric_values["exact_f1"][method],
            metric_values["assignment_score"][method],
            metric_values["functional_coverage"][method],
            metric_values["owner_fit"][method],
            metric_values["expertise_diversity"][method],
            metric_values["all_node_load_imbalance"][method],
            metric_values["direct_rmi"][method],
        )
        for method in methods
    ]
    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set",
            "tasks": len(eval_order),
            "infeasible_tasks_excluded": infeasible_tasks,
            "roster_mode": args.roster_mode,
            "roster_policy": (
                (
                    "Ground-truth roster held fixed"
                    if args.fixed_roster_source == "ground-truth"
                    else "Full TaxaResp native predicted roster held fixed"
                )
                if args.roster_mode == "fixed"
                else (
                    "reselected independently for every partition from the "
                    f"aligned Top-{top_m} union"
                )
            ),
            "fixed_k": (
                "K_P equals the ground-truth roster size per task"
                if use_ground_truth_k
                else "K_P equals the learned TaxaResp region count per task"
            ),
            "assignment": (
                f"aligned projected-cosine Top-{top_m} node scores, region-score "
                "sum, Hungarian unique owner assignment"
            ),
            "equal_size": (
                "minimize squared deviation of non-root node counts over all "
                "connected K-partitions; uniformly reservoir-sample tied optima"
            ),
            "shallow_depth": (
                "minimize the sum of child depths of the K-1 cut edges; "
                "uniformly reservoir-sample tied optima"
            ),
            "random": "uniformly sample K-1 task-tree edges independently by repeat",
            "repeats": args.repeats,
            "seed": args.seed,
            "human_region_validity": (
                "not computed automatically; seed-0 partitions exported for blinded annotation"
            ),
        },
        "summary": summary,
        "learned_roster_reproduction": (
            {
                "mismatch_tasks": len(learned_roster_mismatches),
                "paper_ids": learned_roster_mismatches,
            }
            if args.roster_mode == "end-to-end"
            and args.end_to_end_k_source == "taxaresp"
            else None
        ),
        "authority_audit": authority_audit,
        "optimum_audit": {
            "tasks_with_multiple_equal_size_optima": sum(
                int(row["equal_size_optimum_count"] > 1)
                for row in optimum_audit
            ),
            "tasks_with_multiple_shallow_depth_optima": sum(
                int(row["shallow_depth_optimum_count"] > 1)
                for row in optimum_audit
            ),
            "max_equal_size_optimum_count": max(
                int(row["equal_size_optimum_count"])
                for row in optimum_audit
            ),
            "max_shallow_depth_optimum_count": max(
                int(row["shallow_depth_optimum_count"])
                for row in optimum_audit
            ),
        },
    }
    output_prefix = (
        (
            "x04_partition_end_to_end_gt_k"
            if args.end_to_end_k_source == "ground-truth"
            else "x04_partition_end_to_end"
        )
        if args.roster_mode == "end-to-end"
        else (
            "x04_partition_gt_roster_control"
            if args.fixed_roster_source == "ground-truth"
            else "x04_partition_control"
        )
    )
    (out_dir / f"{output_prefix}_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_tsv(out_dir / f"{output_prefix}_summary.tsv", summary)
    write_tsv(out_dir / f"{output_prefix}_per_task.tsv", per_task_rows)
    write_tsv(out_dir / f"{output_prefix}_optimum_audit.tsv", optimum_audit)
    write_tsv(out_dir / f"{output_prefix}_annotation_seed0.tsv", annotation_rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
