#!/usr/bin/env python3
"""Compare aligned and raw owner assignment with roster and partition fixed.

The control holds each task's native TaxaResp roster and learned responsibility
regions fixed.  It scores every fixed-roster expert for every region in either
the Stage-1-aligned space or the raw embedding space, then applies the same
injective Hungarian owner assignment.  Consequently roster-only metrics must
be invariant; only the owner-to-region permutation can change.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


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
        default=HERE / "outputs/x08_fixed_roster_partition_assignment_dblp",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--score-protocol",
        choices=("full-roster", "topm"),
        default="full-roster",
        help=(
            "Score every fixed-roster expert directly, or preserve the "
            "original per-node Top-M gate."
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def dedupe(values: Sequence[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def resolve_kdd_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (KDD_ROOT / path).resolve()


def load_rosters(path: Path) -> dict[str, list[str]]:
    return {
        str(row["paper_id"]): dedupe(row.get("predictions") or [])
        for row in read_jsonl(path)
    }


def load_regions(path: Path) -> dict[str, list[list[str]]]:
    by_paper: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            nodes = [
                value
                for value in str(row.get("node_ids") or "").split(",")
                if value
            ]
            by_paper[str(row["paper_id"])].append(
                (int(row["region_idx"]), nodes)
            )
    return {
        paper_id: [nodes for _, nodes in sorted(items)]
        for paper_id, items in by_paper.items()
    }


def load_source_owners(path: Path) -> dict[str, dict[int, str]]:
    output: dict[str, dict[int, str]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            output[str(row["paper_id"])][int(row["region_idx"])] = str(
                row["assigned_author_id"]
            )
    return dict(output)


def load_module(name: str, path: Path) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score_fixed_roster(
    *,
    task: Any,
    regions: Sequence[Sequence[str]],
    roster: Sequence[str],
    assigner: Any,
) -> tuple[dict[str, str], list[tuple[int, str, float]], int]:
    """Score all fixed-roster experts, then assign them bijectively."""
    if len(regions) != len(roster):
        raise ValueError(
            f"{task.paper_id}: {len(regions)} regions != {len(roster)} experts"
        )
    role_by_node = {
        str(node_id): str(role_id)
        for role_id, node_id in zip(task.role_record_ids, task.node_ids)
    }
    expert_cols = {
        str(expert_id): int(assigner.author_to_col[str(expert_id)])
        for expert_id in roster
    }
    matrix = np.zeros((len(regions), len(roster)), dtype=np.float64)
    missing_node_expert_pairs = 0
    for region_index, region in enumerate(regions):
        for node_id_raw in region:
            node_id = str(node_id_raw)
            role_id = role_by_node.get(node_id)
            if role_id is None:
                raise ValueError(f"{task.paper_id}: no role id for node {node_id}")
            query = assigner.role_query(role_id)
            cols, vectors = assigner.node_author_matrix(node_id)
            row_by_col = {int(col): index for index, col in enumerate(cols)}
            for roster_index, expert_id in enumerate(roster):
                vector_index = row_by_col.get(expert_cols[str(expert_id)])
                if vector_index is None:
                    missing_node_expert_pairs += 1
                    continue
                matrix[region_index, roster_index] += float(
                    vectors[vector_index] @ query
                )

    rows, cols = linear_sum_assignment(matrix, maximize=True)
    selected = [
        (int(row), str(roster[int(col)]), float(matrix[int(row), int(col)]))
        for row, col in zip(rows, cols)
    ]
    node_to_owner: dict[str, str] = {}
    for region_index, owner, _ in selected:
        for node_id_raw in regions[region_index]:
            node_id = str(node_id_raw)
            if node_id != "__root__":
                node_to_owner[node_id] = owner
    return node_to_owner, selected, missing_node_expert_pairs


def score_fixed_roster_from_rankings(
    *,
    regions: Sequence[Sequence[str]],
    roster: Sequence[str],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
) -> tuple[dict[str, str], list[tuple[int, str, float]], int]:
    """Apply the original Top-M-gated region scorer to a fixed roster."""
    if len(regions) != len(roster):
        raise ValueError(f"{len(regions)} regions != {len(roster)} experts")
    roster_index = {str(expert_id): index for index, expert_id in enumerate(roster)}
    matrix = np.zeros((len(regions), len(roster)), dtype=np.float64)
    missing_node_expert_pairs = 0
    for region_index, region in enumerate(regions):
        for node_id_raw in region:
            node_scores = {
                str(expert_id): float(score)
                for expert_id, score in rankings.get(str(node_id_raw), [])
            }
            for expert_id, column in roster_index.items():
                if expert_id not in node_scores:
                    missing_node_expert_pairs += 1
                    continue
                matrix[region_index, column] += node_scores[expert_id]
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    selected = [
        (int(row), str(roster[int(col)]), float(matrix[int(row), int(col)]))
        for row, col in zip(rows, cols)
    ]
    node_to_owner: dict[str, str] = {}
    for region_index, owner, _ in selected:
        for node_id_raw in regions[region_index]:
            node_id = str(node_id_raw)
            if node_id != "__root__":
                node_to_owner[node_id] = owner
    return node_to_owner, selected, missing_node_expert_pairs


def load_rankings(
    path: Path,
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    output: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for row in read_jsonl(path):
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
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(KDD_ROOT))
    from scripts.evaluate_stage1_full_node_assignment import load_model
    from scripts.evaluate_stage1_trained_topm_union import (
        TrainedTopMUnionEvaluator,
    )
    from scripts.evaluate_stage2_cut_classifier_official import (
        ProjectedTaxonomyAssigner,
    )
    from scripts.evaluate_taxaresp_gain_dist_cut_official import node_rankings
    from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (
        MinimalTreeResolver,
        UntrainedTaxonomyAssigner,
        load_child_to_parents,
    )
    from src.stage1_smoke_training import Stage1Dataset, Stage1Paths

    evaluator = load_module("x08_fixed_assignment_eval", STRUCTURED_EVALUATOR)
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
    stage1_checkpoint = resolve_kdd_path(source_config["stage1_checkpoint"])
    projected_model = load_model(stage1_checkpoint, dataset.input_dim, device)
    aligned_assigner = ProjectedTaxonomyAssigner(
        TrainedTopMUnionEvaluator(dataset, projected_model, device)
    )
    raw_assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=dataset.tasks,
        link_mode="minimal_tree",
        node_weight_mode=node_weight_mode,
        ancestor_resolver=MinimalTreeResolver(
            load_child_to_parents(taxonomy_edges)
        ),
        include_root_node=False,
        root_queries=None,
        candidate_author_ids=dataset.author_ids,
        expert_profile_mode=expert_profile_mode,
    )

    rosters = load_rosters(SOURCE_DIR / "native_size_predictions.jsonl")
    regions = load_regions(SOURCE_DIR / "raw_region_assignments.tsv")
    source_owners = load_source_owners(SOURCE_DIR / "raw_region_assignments.tsv")
    task_by_paper = {str(task.paper_id): task for task in dataset.tasks}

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
    expected = set(eval_order)
    for label, values in (
        ("tasks", task_by_paper),
        ("rosters", rosters),
        ("regions", regions),
        ("source owners", source_owners),
    ):
        if set(values) != expected:
            raise ValueError(f"Task mismatch for {label}")

    methods = {
        "Aligned score + Hungarian": aligned_assigner,
        "Raw cosine + Hungarian": raw_assigner,
    }
    per_task_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    selected_by_method: dict[str, dict[str, dict[int, str]]] = {
        method: {} for method in methods
    }
    source_match_counts = {method: 0 for method in methods}
    total_regions = 0
    top_m = int(source_config["candidate_top_m"])
    aligned_rankings = (
        load_rankings(
            HERE
            / "outputs/x04_partition_controls/aligned_top20_rankings.jsonl"
        )
        if args.score_protocol == "topm"
        else None
    )

    for task_index, paper_id in enumerate(eval_order, start=1):
        task = task_by_paper[paper_id]
        roster = rosters[paper_id]
        task_regions = regions[paper_id]
        total_regions += len(task_regions)
        raw_rankings = (
            node_rankings(task, raw_assigner, top_m)[0]
            if args.score_protocol == "topm"
            else None
        )
        for method, assigner in methods.items():
            if args.score_protocol == "topm":
                rankings = (
                    aligned_rankings[paper_id]
                    if method == "Aligned score + Hungarian"
                    else raw_rankings
                )
                node_to_owner, selected, missing_pairs = (
                    score_fixed_roster_from_rankings(
                        regions=task_regions,
                        roster=roster,
                        rankings=rankings,
                    )
                )
            else:
                node_to_owner, selected, missing_pairs = score_fixed_roster(
                    task=task,
                    regions=task_regions,
                    roster=roster,
                    assigner=assigner,
                )
            selected_map = {
                region_index: owner
                for region_index, owner, _ in selected
            }
            selected_by_method[method][paper_id] = selected_map
            source_match_counts[method] += sum(
                selected_map[index] == source_owners[paper_id][index]
                for index in selected_map
            )
            structured = evaluator.task_metrics(
                metric_nodes[paper_id], roster, node_to_owner, authority
            )
            per_task_rows.append(
                {
                    "paper_id": paper_id,
                    "method": method,
                    "roster_size": len(roster),
                    "region_count": len(task_regions),
                    "functional_coverage": float(
                        structured["functional_coverage"]
                    ),
                    "owner_fit": float(structured["owner_fit"]),
                    "expertise_diversity": float(
                        structured["expertise_diversity"]
                    ),
                    "assignment_objective": float(
                        sum(score for _, _, score in selected)
                    ),
                    "missing_node_expert_pairs": missing_pairs,
                }
            )
            for region_index, owner, score in selected:
                assignment_rows.append(
                    {
                        "paper_id": paper_id,
                        "method": method,
                        "region_idx": region_index,
                        "assigned_owner": owner,
                        "region_score": score,
                        "node_ids": ",".join(task_regions[region_index]),
                    }
                )
        if args.progress_every and (
            task_index % args.progress_every == 0
            or task_index == len(eval_order)
        ):
            print(f"assignment_progress={task_index}/{len(eval_order)}", flush=True)

    aligned_name = "Aligned score + Hungarian"
    raw_name = "Raw cosine + Hungarian"
    changed_tasks = 0
    changed_regions = 0
    for paper_id in eval_order:
        aligned = selected_by_method[aligned_name][paper_id]
        raw = selected_by_method[raw_name][paper_id]
        task_changes = sum(aligned[index] != raw[index] for index in aligned)
        changed_regions += task_changes
        changed_tasks += int(task_changes > 0)

    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        rows = [row for row in per_task_rows if row["method"] == method]
        summary_rows.append(
            {
                "owner_assignment": method,
                "tasks": len(rows),
                "functional_coverage_percent": 100.0
                * float(np.mean([row["functional_coverage"] for row in rows])),
                "owner_fit_percent": 100.0
                * float(np.mean([row["owner_fit"] for row in rows])),
                "expertise_diversity_percent": 100.0
                * float(np.mean([row["expertise_diversity"] for row in rows])),
                "mean_assignment_objective": float(
                    np.mean([row["assignment_objective"] for row in rows])
                ),
                "source_assignment_match_percent": 100.0
                * source_match_counts[method]
                / total_regions,
                "missing_node_expert_pairs": int(
                    sum(row["missing_node_expert_pairs"] for row in rows)
                ),
            }
        )

    audit = {
        "dataset": "DBLP formal 2019 test set",
        "tasks": len(eval_order),
        "fixed_roster": "Native Full TaxaResp roster per task",
        "fixed_partition": "Native Full TaxaResp learned regions per task",
        "score_protocol": (
            (
                f"Original per-node Top-{top_m} gate; fixed-roster experts "
                "outside a node's Top-M contribute zero."
            )
            if args.score_protocol == "topm"
            else (
                "All fixed-roster experts are directly scored at every node "
                "where they have a node-conditioned history profile; no Top-M "
                "retrieval gate is applied. Missing profiles contribute zero."
            )
        ),
        "owner_decoder": "Injective Hungarian assignment",
        "total_regions": total_regions,
        "changed_regions_aligned_vs_raw": changed_regions,
        "changed_region_percent": 100.0 * changed_regions / total_regions,
        "tasks_with_any_assignment_change": changed_tasks,
        "task_change_percent": 100.0 * changed_tasks / len(eval_order),
        "roster_only_metrics_expected_invariant": [
            "Exact F1",
            "team size",
            "Functional Coverage",
            "Expertise Diversity",
        ],
        "authority_audit": authority_audit,
    }
    write_tsv(out_dir / "summary.tsv", summary_rows)
    write_tsv(out_dir / "per_task.tsv", per_task_rows)
    write_tsv(out_dir / "assignments.tsv", assignment_rows)
    (out_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary_rows, "audit": audit}, indent=2))
    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    main()
