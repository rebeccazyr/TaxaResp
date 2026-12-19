#!/usr/bin/env python3
"""Add fixed taxonomy-level controls to the fixed-TaxaResp-roster X04 study."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import compute_r4q1_gt_roster_structural_rules as gt_struct
import compute_r4q1_native_partition_rules as native
import compute_x04_partition_controls as base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base.HERE / "outputs/x04_fixed_taxaresp_with_taxonomy_levels",
    )
    parser.add_argument(
        "--score-cache",
        type=Path,
        default=base.HERE / "outputs/x04_partition_controls/aligned_top20_rankings.jsonl",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--progress-every", type=int, default=50)
    return parser.parse_args()


def load_rankings(path: Path) -> dict[str, dict[str, list[tuple[str, float]]]]:
    output: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for row in base.read_jsonl(path):
        output[str(row["paper_id"])] = {
            str(node_id): [
                (str(expert_id), float(score))
                for expert_id, score in ranking
            ]
            for node_id, ranking in row["rankings"].items()
        }
    return output


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(base.KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(base.KDD_ROOT))
    from scripts.evaluate_taxaresp_gain_dist_cut_official import tree_nodes_and_edges
    from src.stage1_smoke_training import Stage1Dataset, Stage1Paths

    evaluator = base.load_module(
        "x04_fixed_taxaresp_levels_structured_eval",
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
    rankings_by_paper = load_rankings(args.score_cache.resolve())
    rosters = base.load_rosters(base.SOURCE_DIR / "native_size_predictions.jsonl")
    learned_regions = base.load_learned_regions(
        base.SOURCE_DIR / "raw_region_assignments.tsv"
    )
    role_rows_by_paper = base.load_role_rows(paths.role_descriptions_jsonl)

    eval_paths = replace(
        evaluator.dataset_paths()["dblp"],
        role_records_jsonl=paths.role_descriptions_jsonl,
    )
    eval_order, metric_nodes = evaluator.load_task_nodes(eval_paths.role_records_jsonl)
    authority, authority_audit = evaluator.build_authority(eval_paths, metric_nodes)
    task_by_paper = {str(task.paper_id): task for task in dataset.tasks}
    expected = set(eval_order)
    if not all(
        expected == set(source)
        for source in (task_by_paper, rankings_by_paper, rosters, learned_regions)
    ):
        raise ValueError("Task sets differ across inputs")

    methods = (
        "Learned",
        "Equal-size",
        "Shallow-depth",
        "Random",
        "Taxonomy level d=1",
        "Taxonomy level d=2",
    )
    repeats_by_method = {
        "Learned": 1,
        "Equal-size": args.repeats,
        "Shallow-depth": args.repeats,
        "Random": args.repeats,
        "Taxonomy level d=1": 1,
        "Taxonomy level d=2": 1,
    }
    rows: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []

    for task_index, paper_id in enumerate(eval_order):
        task = task_by_paper[paper_id]
        roster = base.dedupe(rosters[paper_id])
        k = len(roster)
        nodes, edges, row_by_node = tree_nodes_and_edges(
            task,
            role_rows_by_paper[paper_id],
        )
        adjacency = base.tree_adjacency(nodes, edges)
        equal_cuts, shallow_cuts, _ = base.sample_structural_optima(
            paper_id=paper_id,
            nodes=nodes,
            edges=edges,
            k=k,
            repeats=args.repeats,
            seed=args.seed,
        )
        random_cuts = base.random_cut_samples(
            paper_id=paper_id,
            edge_count=len(edges),
            k=k,
            repeats=args.repeats,
            seed=args.seed,
        )
        partitions = {
            "Learned": [learned_regions[paper_id]],
            "Equal-size": [
                base.partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in equal_cuts
            ],
            "Shallow-depth": [
                base.partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in shallow_cuts
            ],
            "Random": [
                base.partition_from_cut_indices(nodes, adjacency, cut_set)
                for cut_set in random_cuts
            ],
            "Taxonomy level d=1": [
                native.fixed_level_partition(nodes=nodes, edges=edges, depth=1)
            ],
            "Taxonomy level d=2": [
                native.fixed_level_partition(nodes=nodes, edges=edges, depth=2)
            ],
        }

        for method in methods:
            if len(partitions[method]) != repeats_by_method[method]:
                raise AssertionError(f"Unexpected repeat count for {method}")
            for repeat, regions in enumerate(partitions[method]):
                node_to_owner, selected = gt_struct.assign_with_maximal_roster_coverage(
                    regions=regions,
                    roster=roster,
                    rankings=rankings_by_paper[paper_id],
                )
                owners = [owner for _, owner, _ in selected]
                distinct_owners = len(set(owners))
                structured = evaluator.task_metrics(
                    metric_nodes[paper_id],
                    roster,
                    node_to_owner,
                    authority,
                )
                rows.append(
                    {
                        "paper_id": paper_id,
                        "method": method,
                        "repeat": repeat,
                        "roster_size": k,
                        "region_count": len(regions),
                        "distinct_owners": distinct_owners,
                        "roster_utilization": distinct_owners / k,
                        "assignment_score": float(sum(score for _, _, score in selected)),
                        "owner_fit": float(structured["owner_fit"]),
                        "resp_conn": float(structured["responsibility_connectivity"]),
                        "all_node_imbalance": float(structured["load_imbalance"]),
                        "direct_node_imbalance": gt_struct.direct_rmi(
                            nodes=metric_nodes[paper_id],
                            roster=roster,
                            node_to_owner=node_to_owner,
                        ),
                    }
                )
                if repeat == 0:
                    for region_index, owner, score in selected:
                        region = regions[region_index]
                        annotations.append(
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

    metrics = (
        "roster_size",
        "region_count",
        "distinct_owners",
        "roster_utilization",
        "assignment_score",
        "owner_fit",
        "resp_conn",
        "all_node_imbalance",
        "direct_node_imbalance",
    )
    percent_metrics = {
        "roster_utilization",
        "owner_fit",
        "resp_conn",
        "all_node_imbalance",
        "direct_node_imbalance",
    }
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), int(row["repeat"]))].append(row)
    repeat_rows: list[dict[str, Any]] = []
    for (method, repeat), task_rows in sorted(grouped.items()):
        output: dict[str, Any] = {
            "method": method,
            "repeat": repeat,
            "tasks": len(task_rows),
        }
        for metric in metrics:
            value = float(np.mean([float(row[metric]) for row in task_rows]))
            output[metric] = 100.0 * value if metric in percent_metrics else value
        repeat_rows.append(output)

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        by_method[str(row["method"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        method_rows = by_method[method]
        output: dict[str, Any] = {
            "method": method,
            "tasks": len(eval_order),
            "repeats": len(method_rows),
        }
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in method_rows])
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )
        summary_rows.append(output)

    base.write_tsv(out_dir / "summary.tsv", summary_rows)
    base.write_tsv(out_dir / "per_repeat.tsv", repeat_rows)
    base.write_tsv(out_dir / "per_task.tsv", rows)
    base.write_tsv(out_dir / "annotation_repeat0.tsv", annotations)
    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set",
            "tasks": len(eval_order),
            "fixed_roster": "Full TaxaResp native predicted roster per task",
            "scores": "aligned projected-cosine Top-20 node scores",
            "assignment": (
                "maximum-compatibility assignment using min(region count, roster size) "
                "distinct owners; this equals the original Hungarian bijection when "
                "region count equals roster size"
            ),
            "taxonomy_level_d1": "cut every edge entering task-tree depth 1",
            "taxonomy_level_d2": "cut every edge entering task-tree depth 2",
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
