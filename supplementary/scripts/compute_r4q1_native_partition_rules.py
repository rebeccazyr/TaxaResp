#!/usr/bin/env python3
"""Evaluate native-size learned and rule-based responsibility partitions."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

import compute_x04_partition_controls as base


HISTORY_ROOT = base.KDD_ROOT / (
    "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
    "highconf2_histge5"
)
MEMBERSHIP = base.KDD_ROOT / (
    "outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base.HERE / "outputs/r4q1_native_partition_rules",
    )
    parser.add_argument(
        "--score-cache",
        type=Path,
        default=base.HERE
        / "outputs/x04_partition_controls/aligned_top20_rankings.jsonl",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--random-cut-probability", type=float, default=0.5)
    parser.add_argument("--embed-distance-threshold", type=float, default=0.3065)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress-every", type=int, default=50)
    return parser.parse_args()


def random_variable_partitions(
    *,
    paper_id: str,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    repeats: int,
    probability: float,
    seed: int,
) -> list[list[list[str]]]:
    adjacency = base.tree_adjacency(nodes, edges)
    output = []
    for repeat in range(repeats):
        rng = random.Random(
            base.stable_seed(seed, paper_id, "random-variable-k", repeat)
        )
        cut_indices = tuple(
            index
            for index in range(len(edges))
            if rng.random() < probability
        )
        output.append(
            base.partition_from_cut_indices(
                nodes,
                adjacency,
                cut_indices,
            )
        )
    return output


def fixed_level_partition(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    depth: int,
) -> list[list[str]]:
    depths = base.node_depths(nodes, edges)
    cut_indices = tuple(
        index
        for index, (_, child) in enumerate(edges)
        if depths[child] == depth
    )
    return base.partition_from_cut_indices(
        nodes,
        base.tree_adjacency(nodes, edges),
        cut_indices,
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    if not 0.0 <= args.random_cut_probability <= 1.0:
        raise SystemExit("--random-cut-probability must be in [0, 1]")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(base.KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(base.KDD_ROOT))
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
    from src.citegraph_soft_f1 import evaluate_task as cite_evaluate_task
    from src.citegraph_soft_f1 import load_membership
    from src.embed_soft_f1 import build_expert_mean_embeddings
    from src.embed_soft_f1 import evaluate_task as embed_evaluate_task
    from src.stage1_smoke_training import Stage1Dataset, Stage1Paths

    evaluator = base.load_module(
        "r4q1_native_partition_structured_eval",
        base.STRUCTURED_EVALUATOR,
    )
    source_config = json.loads(
        (base.SOURCE_DIR / "run_config.json").read_text(encoding="utf-8")
    )
    source_paths = source_config["paths"]
    paths = Stage1Paths(
        sample_jsonl=base.resolve_kdd_path(source_paths["sample_jsonl"]),
        role_descriptions_jsonl=base.resolve_kdd_path(
            source_paths["role_descriptions_jsonl"]
        ),
        role_ids_tsv=base.resolve_kdd_path(source_paths["role_ids_tsv"]),
        role_embeddings_npy=base.resolve_kdd_path(
            source_paths["role_embeddings_npy"]
        ),
        history_author_papers_tsv=base.resolve_kdd_path(
            source_paths["history_author_papers_tsv"]
        ),
        history_ids_tsv=base.resolve_kdd_path(source_paths["history_ids_tsv"]),
        history_embeddings_npy=base.resolve_kdd_path(
            source_paths["history_embeddings_npy"]
        ),
        history_paper_fos_weights_tsv=base.resolve_kdd_path(
            source_paths["history_paper_fos_weights_tsv"]
        ),
        expert_profile_dir=base.resolve_kdd_path(
            source_paths["expert_profile_dir"]
        ),
        fos_map_tsv=base.resolve_kdd_path(source_paths["fos_map_tsv"]),
    )
    taxonomy_edges = base.resolve_kdd_path(source_config["taxonomy_edges"])
    stage1_checkpoint = base.resolve_kdd_path(source_config["stage1_checkpoint"])
    top_m = int(source_config["candidate_top_m"])
    dataset = Stage1Dataset(
        paths,
        node_link_mode="minimal_tree",
        node_weight_mode=str(source_config["node_weight_mode"]),
        expert_profile_mode=str(source_config["expert_profile_mode"]),
        taxonomy_edges=taxonomy_edges,
    )
    device = torch.device(args.device)
    model = load_model(stage1_checkpoint, dataset.input_dim, device)
    assigner = ProjectedTaxonomyAssigner(
        TrainedTopMUnionEvaluator(dataset, model, device)
    )
    rankings_by_paper = base.load_or_compute_rankings(
        cache_path=args.score_cache.resolve(),
        tasks=dataset.tasks,
        assigner=assigner,
        node_rankings=node_rankings,
        top_m=top_m,
        rebuild=False,
        progress_every=args.progress_every,
    )

    role_rows_by_paper = base.load_role_rows(paths.role_descriptions_jsonl)
    learned_regions = base.load_learned_regions(
        base.SOURCE_DIR / "raw_region_assignments.tsv"
    )
    base_eval_paths = evaluator.dataset_paths()["dblp"]
    eval_paths = replace(
        base_eval_paths,
        role_records_jsonl=paths.role_descriptions_jsonl,
    )
    eval_order, metric_nodes = evaluator.load_task_nodes(
        eval_paths.role_records_jsonl
    )
    authority, authority_audit = evaluator.build_authority(
        eval_paths,
        metric_nodes,
    )
    task_by_paper = {str(task.paper_id): task for task in dataset.tasks}
    if set(eval_order) != set(task_by_paper) or set(eval_order) != set(learned_regions):
        raise ValueError("Task sets differ across inputs")

    methods = (
        "Learned boundary (native)",
        "Equal-size K=3",
        "Random variable-K",
        "Taxonomy level d=1",
        "Taxonomy level d=2",
    )
    repeat_counts = {
        "Learned boundary (native)": 1,
        "Equal-size K=3": args.repeats,
        "Random variable-K": args.repeats,
        "Taxonomy level d=1": 1,
        "Taxonomy level d=2": 1,
    }
    per_task_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    needed_experts: set[str] = set()

    for task_index, paper_id in enumerate(eval_order):
        task = task_by_paper[paper_id]
        nodes, edges, row_by_node = tree_nodes_and_edges(
            task,
            role_rows_by_paper[paper_id],
        )
        if len(nodes) < 3:
            raise ValueError(f"{paper_id}: fewer than three task-tree nodes")
        rankings = rankings_by_paper[paper_id]
        candidate_pool = sorted(
            {
                expert_id
                for ranking in rankings.values()
                for expert_id, _ in ranking
            }
        )
        equal_cuts, _, _ = base.sample_structural_optima(
            paper_id=paper_id,
            nodes=nodes,
            edges=edges,
            k=3,
            repeats=args.repeats,
            seed=args.seed,
        )
        adjacency = base.tree_adjacency(nodes, edges)
        partitions = {
            "Learned boundary (native)": [learned_regions[paper_id]],
            "Equal-size K=3": [
                base.partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in equal_cuts
            ],
            "Random variable-K": random_variable_partitions(
                paper_id=paper_id,
                nodes=nodes,
                edges=edges,
                repeats=args.repeats,
                probability=args.random_cut_probability,
                seed=args.seed,
            ),
            "Taxonomy level d=1": [
                fixed_level_partition(nodes=nodes, edges=edges, depth=1)
            ],
            "Taxonomy level d=2": [
                fixed_level_partition(nodes=nodes, edges=edges, depth=2)
            ],
        }
        for method in methods:
            if len(partitions[method]) != repeat_counts[method]:
                raise AssertionError(f"Unexpected repeats for {method}")
            for repeat, regions in enumerate(partitions[method]):
                node_to_owner, selected = base.assign_partition(
                    regions=regions,
                    candidate_pool=candidate_pool,
                    rankings=rankings,
                    score_regions=score_regions,
                    assign_region_owners=assign_region_owners,
                )
                roster = [
                    owner
                    for _, owner, _ in sorted(selected, key=lambda item: item[0])
                ]
                if len(roster) != len(regions):
                    raise ValueError(f"{paper_id}: incomplete owner assignment")
                metrics = base.task_metrics(
                    evaluator=evaluator,
                    nodes=metric_nodes[paper_id],
                    roster=roster,
                    node_to_owner=node_to_owner,
                    authority=authority,
                )
                gold = base.dedupe(task.author_ids)
                exact = base.exact_f1(roster, gold)
                needed_experts.update(roster)
                needed_experts.update(gold)
                per_task_rows.append(
                    {
                        "paper_id": paper_id,
                        "method": method,
                        "repeat": repeat,
                        "region_count": len(regions),
                        "predicted_roster": ",".join(roster),
                        "gold_roster": ",".join(gold),
                        "exact_f1": exact,
                        "size_error": abs(len(roster) - len(gold)),
                        "assignment_score": float(
                            sum(score for _, _, score in selected)
                        ),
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
            print(f"partition_progress={task_index + 1}/{len(eval_order)}", flush=True)

    expert_vectors, vector_audit = build_expert_mean_embeddings(
        HISTORY_ROOT / "test_history_embedding_inputs/author_history_papers.tsv",
        HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embedding_ids.tsv",
        HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embeddings.npy",
        needed_experts,
    )
    membership = load_membership(MEMBERSHIP)
    for index, row in enumerate(per_task_rows, start=1):
        predicted = base.dedupe(str(row["predicted_roster"]).split(","))
        gold = base.dedupe(str(row["gold_roster"]).split(","))
        embed = embed_evaluate_task(
            predicted,
            gold,
            expert_vectors,
            distance_threshold=args.embed_distance_threshold,
        )
        cite = cite_evaluate_task(predicted, gold, membership)
        row["embed_soft_f1"] = float(embed["embed_soft_f1"])
        row["citegraph_soft_f1"] = float(cite["citegraph_soft_f1"])
        if index % 5000 == 0 or index == len(per_task_rows):
            print(f"soft_metric_progress={index}/{len(per_task_rows)}", flush=True)

    repeat_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in per_task_rows:
        repeat_groups[(str(row["method"]), int(row["repeat"]))].append(row)
    repeat_rows: list[dict[str, Any]] = []
    scalar_metrics = (
        "exact_f1",
        "embed_soft_f1",
        "citegraph_soft_f1",
        "region_count",
        "size_error",
        "assignment_score",
        "functional_coverage",
        "owner_fit",
        "expertise_diversity",
        "all_node_load_imbalance",
        "direct_rmi",
    )
    for (method, repeat), task_rows in sorted(repeat_groups.items()):
        repeat_row: dict[str, Any] = {
            "method": method,
            "repeat": repeat,
            "tasks": len(task_rows),
        }
        for metric in scalar_metrics:
            value = float(np.mean([float(row[metric]) for row in task_rows]))
            repeat_row[metric] = (
                100.0 * value
                if metric
                in {
                    "exact_f1",
                    "embed_soft_f1",
                    "citegraph_soft_f1",
                    "functional_coverage",
                    "owner_fit",
                    "expertise_diversity",
                    "all_node_load_imbalance",
                    "direct_rmi",
                }
                else value
            )
        repeat_rows.append(repeat_row)

    rows_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        rows_by_method[str(row["method"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        method_rows = rows_by_method[method]
        summary: dict[str, Any] = {
            "method": method,
            "tasks": len(eval_order),
            "repeats": len(method_rows),
        }
        for metric in scalar_metrics:
            values = np.asarray(
                [float(row[metric]) for row in method_rows],
                dtype=np.float64,
            )
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )
        summary_rows.append(summary)

    base.write_tsv(out_dir / "summary.tsv", summary_rows)
    base.write_tsv(out_dir / "per_repeat.tsv", repeat_rows)
    base.write_tsv(out_dir / "per_task.tsv", per_task_rows)
    base.write_tsv(out_dir / "annotation_repeat0.tsv", annotation_rows)
    write_jsonl(
        out_dir / "predictions_repeat0.jsonl",
        (
            {
                "paper_id": row["paper_id"],
                "method": row["method"],
                "ground_truth_author_ids": base.dedupe(
                    str(row["gold_roster"]).split(",")
                ),
                "predicted_author_ids": base.dedupe(
                    str(row["predicted_roster"]).split(",")
                ),
            }
            for row in per_task_rows
            if int(row["repeat"]) == 0
        ),
    )
    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set",
            "tasks": len(eval_order),
            "candidate_retrieval": f"aligned Top-{top_m} union",
            "owner_assignment": "Hungarian distinct owner per connected region",
            "equal_size": "exactly three connected regions",
            "random_variable_k": (
                "each tree edge is independently cut with probability "
                f"{args.random_cut_probability}; the region count is induced"
            ),
            "taxonomy_level_d1": "cut every edge entering depth 1",
            "taxonomy_level_d2": "cut every edge entering depth 2",
            "upper_component": "retained as a responsibility region",
            "repeats": args.repeats,
            "seed": args.seed,
            "embed_distance_threshold": args.embed_distance_threshold,
            "citegraph_membership": str(MEMBERSHIP),
        },
        "vector_audit": vector_audit,
        "authority_audit": authority_audit,
        "summary": summary_rows,
    }
    (out_dir / "run_config_and_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
