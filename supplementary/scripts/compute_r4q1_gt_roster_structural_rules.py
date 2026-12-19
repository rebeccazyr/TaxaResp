#!/usr/bin/env python3
"""Compare native partition rules with a fixed ground-truth roster.

Each rule determines its own number of connected regions.  Region ownership is
then optimized over the ground-truth members using full (untruncated) aligned
node--expert scores.  The assignment uses as many distinct roster members as
possible; when regions outnumber members, excess regions may reuse an owner.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import compute_r4q1_native_partition_rules as native
import compute_x04_partition_controls as base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base.HERE / "outputs/r4q1_gt_roster_structural_rules",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--random-cut-probability", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def full_roster_rankings(
    *,
    task: Any,
    roster: Sequence[str],
    assigner: Any,
) -> dict[str, list[tuple[str, float]]]:
    """Return aligned scores for every node and every ground-truth member."""
    rankings: dict[str, list[tuple[str, float]]] = {}
    for role_id, node_id in zip(task.role_record_ids, task.node_ids):
        query = assigner.role_query(role_id)
        cols, matrix = (
            assigner.root_author_matrix()
            if node_id == "__root__"
            else assigner.node_author_matrix(node_id)
        )
        row_by_col = {int(col): row for row, col in enumerate(cols)}
        scored: list[tuple[str, float]] = []
        for expert_id in roster:
            col = assigner.author_to_col.get(str(expert_id))
            row = row_by_col.get(int(col)) if col is not None else None
            score = float(matrix[row] @ query) if row is not None else 0.0
            scored.append((str(expert_id), score))
        rankings[str(node_id)] = scored
    return rankings


def region_score_matrix(
    *,
    regions: Sequence[Sequence[str]],
    roster: Sequence[str],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
) -> np.ndarray:
    score_by_node = {
        str(node_id): {str(expert): float(score) for expert, score in ranking}
        for node_id, ranking in rankings.items()
    }
    matrix = np.zeros((len(regions), len(roster)), dtype=np.float64)
    for region_index, region in enumerate(regions):
        for expert_index, expert_id in enumerate(roster):
            matrix[region_index, expert_index] = sum(
                score_by_node.get(str(node_id), {}).get(str(expert_id), 0.0)
                for node_id in region
            )
    return matrix


def assign_with_maximal_roster_coverage(
    *,
    regions: Sequence[Sequence[str]],
    roster: Sequence[str],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
) -> tuple[dict[str, str], list[tuple[int, str, float]]]:
    """Maximize score while using min(#regions, #members) distinct owners."""
    if not regions or not roster:
        return {}, []
    scores = region_score_matrix(
        regions=regions,
        roster=roster,
        rankings=rankings,
    )
    region_count, member_count = scores.shape
    owner_index_by_region: dict[int, int] = {}
    if region_count >= member_count:
        # Give every member one distinct representative region.  The delta
        # objective accounts for the best unconstrained owner of each region;
        # all remaining regions then keep that best owner.
        best_owner = np.argmax(scores, axis=1)
        best_score = scores[np.arange(region_count), best_owner]
        deltas = scores - best_score[:, None]
        rows, cols = linear_sum_assignment(deltas, maximize=True)
        owner_index_by_region.update(
            {int(row): int(col) for row, col in zip(rows, cols)}
        )
        for region_index in range(region_count):
            owner_index_by_region.setdefault(
                region_index,
                int(best_owner[region_index]),
            )
    else:
        # There are too few regions to use the entire roster; use a distinct
        # member for every region and maximize total compatibility.
        rows, cols = linear_sum_assignment(scores, maximize=True)
        owner_index_by_region.update(
            {int(row): int(col) for row, col in zip(rows, cols)}
        )

    selected: list[tuple[int, str, float]] = []
    node_to_owner: dict[str, str] = {}
    for region_index in range(region_count):
        owner_index = owner_index_by_region[region_index]
        owner = str(roster[owner_index])
        selected.append(
            (region_index, owner, float(scores[region_index, owner_index]))
        )
        for node_id in regions[region_index]:
            if node_id != "__root__":
                node_to_owner[str(node_id)] = owner
    return node_to_owner, selected


def direct_rmi(
    *,
    nodes: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    node_to_owner: Mapping[str, str],
) -> float:
    loads = {str(expert_id): 0.0 for expert_id in roster}
    for node in nodes:
        if not bool(node.get("is_direct")):
            continue
        node_id = str(node["node_id"])
        owner = node_to_owner.get(node_id)
        if owner is not None:
            loads[owner] += float(node.get("node_weight") or 1.0)
    return base.normalized_population_cv(list(loads.values()))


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
    from scripts.evaluate_stage2_cut_classifier_official import ProjectedTaxonomyAssigner
    from scripts.evaluate_taxaresp_gain_dist_cut_official import tree_nodes_and_edges
    from src.stage1_smoke_training import Stage1Dataset, Stage1Paths

    evaluator = base.load_module(
        "r4q1_gt_roster_structured_eval",
        base.STRUCTURED_EVALUATOR,
    )
    source_config = json.loads(
        (base.SOURCE_DIR / "run_config.json").read_text(encoding="utf-8")
    )
    source_paths = source_config["paths"]
    paths = Stage1Paths(
        sample_jsonl=base.resolve_kdd_path(source_paths["sample_jsonl"]),
        role_descriptions_jsonl=base.resolve_kdd_path(source_paths["role_descriptions_jsonl"]),
        role_ids_tsv=base.resolve_kdd_path(source_paths["role_ids_tsv"]),
        role_embeddings_npy=base.resolve_kdd_path(source_paths["role_embeddings_npy"]),
        history_author_papers_tsv=base.resolve_kdd_path(source_paths["history_author_papers_tsv"]),
        history_ids_tsv=base.resolve_kdd_path(source_paths["history_ids_tsv"]),
        history_embeddings_npy=base.resolve_kdd_path(source_paths["history_embeddings_npy"]),
        history_paper_fos_weights_tsv=base.resolve_kdd_path(source_paths["history_paper_fos_weights_tsv"]),
        expert_profile_dir=base.resolve_kdd_path(source_paths["expert_profile_dir"]),
        fos_map_tsv=base.resolve_kdd_path(source_paths["fos_map_tsv"]),
    )
    dataset = Stage1Dataset(
        paths,
        node_link_mode="minimal_tree",
        node_weight_mode=str(source_config["node_weight_mode"]),
        expert_profile_mode=str(source_config["expert_profile_mode"]),
        taxonomy_edges=base.resolve_kdd_path(source_config["taxonomy_edges"]),
    )
    device = torch.device(args.device)
    model = load_model(
        base.resolve_kdd_path(source_config["stage1_checkpoint"]),
        dataset.input_dim,
        device,
    )
    assigner = ProjectedTaxonomyAssigner(
        TrainedTopMUnionEvaluator(dataset, model, device)
    )

    role_rows_by_paper = base.load_role_rows(paths.role_descriptions_jsonl)
    learned_regions = base.load_learned_regions(
        base.SOURCE_DIR / "raw_region_assignments.tsv"
    )
    eval_paths = replace(
        evaluator.dataset_paths()["dblp"],
        role_records_jsonl=paths.role_descriptions_jsonl,
    )
    eval_order, metric_nodes = evaluator.load_task_nodes(eval_paths.role_records_jsonl)
    authority, authority_audit = evaluator.build_authority(eval_paths, metric_nodes)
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

    for task_index, paper_id in enumerate(eval_order):
        task = task_by_paper[paper_id]
        roster = base.dedupe(task.author_ids)
        nodes, edges, row_by_node = tree_nodes_and_edges(
            task,
            role_rows_by_paper[paper_id],
        )
        rankings = full_roster_rankings(
            task=task,
            roster=roster,
            assigner=assigner,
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
            "Random variable-K": native.random_variable_partitions(
                paper_id=paper_id,
                nodes=nodes,
                edges=edges,
                repeats=args.repeats,
                probability=args.random_cut_probability,
                seed=args.seed,
            ),
            "Taxonomy level d=1": [
                native.fixed_level_partition(nodes=nodes, edges=edges, depth=1)
            ],
            "Taxonomy level d=2": [
                native.fixed_level_partition(nodes=nodes, edges=edges, depth=2)
            ],
        }

        for method in methods:
            if len(partitions[method]) != repeat_counts[method]:
                raise AssertionError(f"Unexpected repeats for {method}")
            for repeat, regions in enumerate(partitions[method]):
                node_to_owner, selected = assign_with_maximal_roster_coverage(
                    regions=regions,
                    roster=roster,
                    rankings=rankings,
                )
                owners = [owner for _, owner, _ in selected]
                distinct_owners = len(set(owners))
                owner_counts = np.asarray(
                    [owners.count(expert_id) for expert_id in roster],
                    dtype=np.float64,
                )
                structured = evaluator.task_metrics(
                    metric_nodes[paper_id],
                    roster,
                    node_to_owner,
                    authority,
                )
                total_assignment_score = float(
                    sum(score for _, _, score in selected)
                )
                per_task_rows.append(
                    {
                        "paper_id": paper_id,
                        "method": method,
                        "repeat": repeat,
                        "gold_roster_size": len(roster),
                        "region_count": len(regions),
                        "distinct_owners": distinct_owners,
                        "owner_utilization": distinct_owners / len(roster),
                        "regions_per_used_owner": len(regions) / distinct_owners,
                        "max_region_share": float(owner_counts.max() / len(regions)),
                        "assignment_score": total_assignment_score,
                        "assignment_score_per_node": total_assignment_score / len(nodes),
                        "functional_coverage": float(structured["functional_coverage"]),
                        "owner_fit": float(structured["owner_fit"]),
                        "expertise_diversity": float(structured["expertise_diversity"]),
                        "responsibility_connectivity": float(structured["responsibility_connectivity"]),
                        "all_node_load_imbalance": float(structured["load_imbalance"]),
                        "direct_rmi": direct_rmi(
                            nodes=metric_nodes[paper_id],
                            roster=roster,
                            node_to_owner=node_to_owner,
                        ),
                    }
                )
                if repeat == 0:
                    for region_index, owner, score in selected:
                        region = regions[region_index]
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
                                    str(row_by_node.get(node_id, {}).get("node_name", node_id))
                                    for node_id in region
                                ),
                            }
                        )
        if args.progress_every and (
            (task_index + 1) % args.progress_every == 0
            or task_index + 1 == len(eval_order)
        ):
            print(f"partition_progress={task_index + 1}/{len(eval_order)}", flush=True)

    scalar_metrics = (
        "gold_roster_size",
        "region_count",
        "distinct_owners",
        "owner_utilization",
        "regions_per_used_owner",
        "max_region_share",
        "assignment_score",
        "assignment_score_per_node",
        "functional_coverage",
        "owner_fit",
        "expertise_diversity",
        "responsibility_connectivity",
        "all_node_load_imbalance",
        "direct_rmi",
    )
    percent_metrics = {
        "owner_utilization",
        "max_region_share",
        "functional_coverage",
        "owner_fit",
        "expertise_diversity",
        "responsibility_connectivity",
        "all_node_load_imbalance",
        "direct_rmi",
    }
    repeat_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in per_task_rows:
        repeat_groups[(str(row["method"]), int(row["repeat"]))].append(row)
    repeat_rows: list[dict[str, Any]] = []
    for (method, repeat), rows in sorted(repeat_groups.items()):
        output: dict[str, Any] = {
            "method": method,
            "repeat": repeat,
            "tasks": len(rows),
        }
        for metric in scalar_metrics:
            value = float(np.mean([float(row[metric]) for row in rows]))
            output[metric] = 100.0 * value if metric in percent_metrics else value
        repeat_rows.append(output)

    rows_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        rows_by_method[str(row["method"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        method_rows = rows_by_method[method]
        output: dict[str, Any] = {
            "method": method,
            "tasks": len(eval_order),
            "repeats": len(method_rows),
        }
        for metric in scalar_metrics:
            values = np.asarray(
                [float(row[metric]) for row in method_rows],
                dtype=np.float64,
            )
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )
        summary_rows.append(output)

    base.write_tsv(out_dir / "summary.tsv", summary_rows)
    base.write_tsv(out_dir / "per_repeat.tsv", repeat_rows)
    base.write_tsv(out_dir / "per_task.tsv", per_task_rows)
    base.write_tsv(out_dir / "annotation_repeat0.tsv", annotation_rows)
    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set",
            "tasks": len(eval_order),
            "roster": "ground-truth roster fixed for every partition",
            "node_expert_scores": "full Stage-1-aligned scores over all ground-truth members; no Top-M truncation",
            "owner_assignment": (
                "maximum-compatibility assignment using min(region count, roster size) "
                "distinct owners; excess regions may reuse owners"
            ),
            "equal_size": "exactly three connected regions",
            "random_variable_k": (
                "each tree edge independently cut with probability "
                f"{args.random_cut_probability}; region count is induced"
            ),
            "taxonomy_level_d1": "cut every edge entering depth 1",
            "taxonomy_level_d2": "cut every edge entering depth 2",
            "upper_component": "retained as a responsibility region",
            "repeats": args.repeats,
            "seed": args.seed,
        },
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
