#!/usr/bin/env python3
"""Evaluate oracle teacher cuts followed by full-pool Top-C Hungarian assignment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import (  # noqa: E402
    load_role_rows_by_paper,
    paths_from_args,
    task_node_expert_scores,
    tree_nodes_and_edges,
)
from scripts.compare_bruteforce_dp_teacher_labels_train import exact_dp_teacher_labels  # noqa: E402
from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_official_test_paths  # noqa: E402
from src.stage1_smoke_training import Stage1Task, load_fos_name_to_id, load_tasks  # noqa: E402


GPT5_MINI_MIN_TREE_TEST = Path("outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini")


def parse_args() -> argparse.Namespace:
    defaults = canonical_official_test_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_TEST / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_TEST / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_TEST / "role_description_embeddings.npy"))
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument("--history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--top-c", type=int, default=20)
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--assignment-region-score-mode",
        choices=("sum", "mean"),
        default="sum",
        help="How node scores are aggregated when assigning oracle regions to full-pool experts.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/oracle_cut_full_pool_assignment/minimal_tree_official_test_500_gpt5mini_topc20",
    )
    return parser.parse_args()


def region_scores_full_pool(
    region_nodes: Sequence[str],
    role_id_by_node: Mapping[str, str],
    task: Stage1Task,
    assigner: UntrainedTaxonomyAssigner,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    score_sum = np.zeros(len(assigner.author_ids), dtype=np.float32)
    valid_counts = np.zeros(len(assigner.author_ids), dtype=np.int32)
    for node_id in region_nodes:
        role_id = role_id_by_node.get(node_id)
        if not role_id:
            continue
        query = assigner.role_query(role_id)
        cols, expert_matrix = assigner.node_author_matrix(node_id)
        if len(cols) == 0:
            continue
        scores = expert_matrix @ query
        score_sum[cols] += scores.astype(np.float32, copy=False)
        valid_counts[cols] += 1

    region_scores = np.full(len(assigner.author_ids), -np.inf, dtype=np.float32)
    valid = valid_counts > 0
    if mode == "mean":
        region_scores[valid] = score_sum[valid] / valid_counts[valid].astype(np.float32)
    else:
        region_scores[valid] = score_sum[valid]
    return region_scores, valid_counts


def top_indices(scores: np.ndarray, top_c: int) -> np.ndarray:
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) == 0:
        return valid
    k = min(top_c, len(valid))
    valid_scores = scores[valid]
    if len(valid) <= k:
        order = np.argsort(-valid_scores)
        return valid[order]
    local = np.argpartition(-valid_scores, k - 1)[:k]
    local = local[np.argsort(-valid_scores[local])]
    return valid[local]


def assign_oracle_regions_full_pool(
    regions: Sequence[Sequence[str]],
    role_id_by_node: Mapping[str, str],
    task: Stage1Task,
    assigner: UntrainedTaxonomyAssigner,
    top_c: int,
    score_mode: str,
) -> tuple[list[dict[str, object]], float, int]:
    region_score_vectors: list[np.ndarray] = []
    region_valid_counts: list[np.ndarray] = []
    candidate_cols: set[int] = set()

    for region_nodes in regions:
        scores, valid_counts = region_scores_full_pool(region_nodes, role_id_by_node, task, assigner, score_mode)
        region_score_vectors.append(scores)
        region_valid_counts.append(valid_counts)
        candidate_cols.update(int(idx) for idx in top_indices(scores, top_c))

    candidate_list = sorted(candidate_cols)
    if not regions or not candidate_list:
        return [], -math.inf, len(candidate_list)

    score_matrix = np.full((len(regions), len(candidate_list)), -1.0e9, dtype=np.float32)
    for region_idx, scores in enumerate(region_score_vectors):
        score_matrix[region_idx, :] = scores[candidate_list]

    row_ind, col_ind = linear_sum_assignment(score_matrix, maximize=True)
    selected_by_region = {
        int(row): int(candidate_list[int(col)])
        for row, col in zip(row_ind, col_ind)
        if score_matrix[int(row), int(col)] > -1.0e8
    }

    assignments: list[dict[str, object]] = []
    objective = 0.0
    for region_idx, region_nodes in enumerate(regions):
        col = selected_by_region.get(region_idx)
        if col is None:
            assignments.append(
                {
                    "region_idx": region_idx,
                    "pred_author_id": "",
                    "region_score": "",
                    "valid_node_count_for_pred": 0,
                    "top_c_candidates_for_region": int(np.isfinite(region_score_vectors[region_idx]).sum()),
                }
            )
            continue
        score = float(region_score_vectors[region_idx][col])
        objective += score
        assignments.append(
            {
                "region_idx": region_idx,
                "pred_author_id": assigner.author_ids[col],
                "region_score": f"{score:.10g}",
                "valid_node_count_for_pred": int(region_valid_counts[region_idx][col]),
                "top_c_candidates_for_region": min(top_c, int(np.isfinite(region_score_vectors[region_idx]).sum())),
            }
        )
    return assignments, objective, len(candidate_list)


def format_nodes(node_ids: Sequence[str], row_by_node: Mapping[str, dict]) -> tuple[str, str]:
    return (
        ",".join(node_ids),
        " | ".join(str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in node_ids),
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_from_args(args)

    missing = [str(path) for path in asdict(paths).values() if path and not Path(path).exists()]
    if not Path(args.taxonomy_edges).exists():
        missing.append(args.taxonomy_edges)
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    tasks = load_tasks(paths.sample_jsonl, paths.role_descriptions_jsonl, name_to_fos_id, max_papers=args.max_papers)
    role_rows_by_paper = load_role_rows_by_paper(paths.role_descriptions_jsonl)
    resolver = MinimalTreeResolver(load_child_to_parents(Path(args.taxonomy_edges)))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode="unweighted",
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
    )

    per_task_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    oracle_rows: list[dict[str, object]] = []
    paper_jsonl_rows: list[dict[str, object]] = []

    macro_p: list[float] = []
    macro_r: list[float] = []
    macro_f1: list[float] = []
    raw_region_p: list[float] = []
    total_pred = 0
    total_gold = 0
    total_hits = 0
    raw_total = 0
    raw_hits = 0
    skipped_papers = 0
    total_combinations = 0

    for paper_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
        role_id_by_node = {node_id: role_id for role_id, node_id in zip(task.role_record_ids, task.node_ids)}
        team = list(task.author_ids)
        combo_count = math.comb(len(edges), len(team) - 1) if 0 <= len(team) - 1 <= len(edges) else 0
        total_combinations += combo_count
        skip_reason = ""
        labels = {edge: 0 for edge in edges}
        best_j = -math.inf
        oracle_regions: list[list[str]] = []
        oracle_assignment_by_region: dict[int, str] = {}
        oracle_score_by_region: dict[int, float] = {}
        predicted_assignments: list[dict[str, object]] = []
        assignment_objective = -math.inf
        candidate_pool_size = 0
        valid_node_expert_pairs = 0
        nodes_with_any_gold_candidate = 0

        if len(nodes) == 0:
            skip_reason = "missing_role_rows"
        elif len(edges) != max(0, len(nodes) - 1):
            skip_reason = "role_edges_do_not_form_tree"
        elif len(team) > len(nodes):
            skip_reason = "team_larger_than_node_count"
        else:
            scores, valid_counts = task_node_expert_scores(task, assigner)
            valid_node_expert_pairs = len(scores)
            nodes_with_any_gold_candidate = sum(1 for count in valid_counts.values() if count > 0)
            oracle = exact_dp_teacher_labels(nodes, edges, team, scores)
            best_j = oracle.best_j
            labels = oracle.labels
            if best_j == -math.inf:
                skip_reason = "all_oracle_cuts_invalid"
            else:
                for region_idx, region in enumerate(oracle.regions):
                    node_ids = sorted(region.node_ids)
                    oracle_regions.append(node_ids)
                    oracle_assignment_by_region[region_idx] = team[region.expert_idx]
                    oracle_score_by_region[region_idx] = float(region.score)
                predicted_assignments, assignment_objective, candidate_pool_size = assign_oracle_regions_full_pool(
                    regions=oracle_regions,
                    role_id_by_node=role_id_by_node,
                    task=task,
                    assigner=assigner,
                    top_c=args.top_c,
                    score_mode=args.assignment_region_score_mode,
                )
                if len([row for row in predicted_assignments if row["pred_author_id"]]) < len(oracle_regions):
                    skip_reason = "assignment_incomplete"

        for parent, child in edges:
            edge_rows.append(
                {
                    "paper_id": task.paper_id,
                    "parent_node_id": parent,
                    "parent_node_name": row_by_node.get(parent, {}).get("node_name", ""),
                    "child_node_id": child,
                    "child_node_name": row_by_node.get(child, {}).get("node_name", ""),
                    "oracle_label_cut": labels.get((parent, child), 0),
                    "oracle_best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
                    "skip_reason": skip_reason,
                }
            )

        gold = set(team)
        pred_raw = [str(row["pred_author_id"]) for row in predicted_assignments if row.get("pred_author_id")]
        pred_set = set(pred_raw)
        hits = len(pred_set & gold)
        precision = safe_div(hits, len(pred_set))
        recall = safe_div(hits, len(gold))
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        raw_task_hits = sum(1 for author_id in pred_raw if author_id in gold)
        raw_precision = safe_div(raw_task_hits, len(pred_raw))

        if skip_reason:
            skipped_papers += 1
        macro_p.append(precision)
        macro_r.append(recall)
        macro_f1.append(f1)
        raw_region_p.append(raw_precision)
        total_pred += len(pred_set)
        total_gold += len(gold)
        total_hits += hits
        raw_total += len(pred_raw)
        raw_hits += raw_task_hits

        assignment_by_region = {int(row["region_idx"]): row for row in predicted_assignments}
        for region_idx, node_ids in enumerate(oracle_regions):
            pred_row = assignment_by_region.get(region_idx, {})
            node_ids_str, node_names_str = format_nodes(node_ids, row_by_node)
            pred_author = str(pred_row.get("pred_author_id") or "")
            region_rows.append(
                {
                    "paper_id": task.paper_id,
                    "region_idx": region_idx,
                    "oracle_author_id": oracle_assignment_by_region.get(region_idx, ""),
                    "oracle_region_score": f"{oracle_score_by_region.get(region_idx, float('nan')):.10g}",
                    "pred_author_id": pred_author,
                    "assignment_region_score": pred_row.get("region_score", ""),
                    "is_gold": int(pred_author in gold) if pred_author else 0,
                    "valid_node_count_for_pred": pred_row.get("valid_node_count_for_pred", ""),
                    "top_c_candidates_for_region": pred_row.get("top_c_candidates_for_region", ""),
                    "node_ids": node_ids_str,
                    "node_names": node_names_str,
                }
            )

        oracle_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "team_size": len(team),
                "node_count": len(nodes),
                "edge_count": len(edges),
                "combination_count": combo_count,
                "oracle_best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
                "oracle_region_count": len(oracle_regions),
                "oracle_cut_count": sum(labels.values()),
                "valid_node_expert_pairs": valid_node_expert_pairs,
                "nodes_with_any_gold_candidate": nodes_with_any_gold_candidate,
                "skip_reason": skip_reason,
            }
        )
        per_task_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "gold_team_size": len(gold),
                "oracle_region_count": len(oracle_regions),
                "pred_size_raw": len(pred_raw),
                "pred_size_dedup": len(pred_set),
                "hits_dedup": hits,
                "precision_dedup": f"{precision:.8g}",
                "recall_dedup": f"{recall:.8g}",
                "f1_dedup": f"{f1:.8g}",
                "raw_region_assignment_precision": f"{raw_precision:.8g}",
                "oracle_best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
                "assignment_objective": "" if assignment_objective == -math.inf else f"{assignment_objective:.10g}",
                "candidate_pool_size": candidate_pool_size,
                "skip_reason": skip_reason,
                "gold_author_ids": ",".join(team),
                "pred_author_ids_raw": ",".join(pred_raw),
                "pred_author_ids_dedup": ",".join(sorted(pred_set)),
            }
        )
        paper_jsonl_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "gold_author_ids": team,
                "oracle_best_j": None if best_j == -math.inf else best_j,
                "oracle_regions": [
                    {
                        "region_idx": idx,
                        "oracle_author_id": oracle_assignment_by_region.get(idx, ""),
                        "oracle_region_score": oracle_score_by_region.get(idx),
                        "node_ids": node_ids,
                    }
                    for idx, node_ids in enumerate(oracle_regions)
                ],
                "predicted_assignments": predicted_assignments,
                "skip_reason": skip_reason,
            }
        )

        if args.progress_every > 0 and (paper_idx % args.progress_every == 0 or paper_idx == len(tasks)):
            print(
                json.dumps(
                    {
                        "paper_index": paper_idx,
                        "papers": len(tasks),
                        "paper_id": task.paper_id,
                        "oracle_regions": len(oracle_regions),
                        "pred_hits": hits,
                        "skip_reason": skip_reason,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    micro_p = safe_div(total_hits, total_pred)
    micro_r = safe_div(total_hits, total_gold)
    micro_f1 = safe_div(2.0 * micro_p * micro_r, micro_p + micro_r)
    metrics = {
        "split": "official_test",
        "method": "oracle_teacher_cut_full_pool_topc_hungarian",
        "papers": len(tasks),
        "skipped_papers": skipped_papers,
        "teacher_oracle_uses_groundtruth_team": 1,
        "assignment_uses_groundtruth_team": 0,
        "candidate_top_c": args.top_c,
        "candidate_authors": len(assigner.author_ids),
        "task_nodes": sum(len(task.node_ids) for task in tasks),
        "link_mode": "minimal_tree",
        "node_weight_mode": "unweighted",
        "teacher_region_score_mode": "mean_valid_node_scores",
        "assignment_region_score_mode": args.assignment_region_score_mode,
        "total_oracle_cut_combinations": total_combinations,
        "micro_precision_dedup": micro_p,
        "micro_recall_dedup": micro_r,
        "micro_f1_dedup": micro_f1,
        "macro_precision_dedup": float(np.mean(macro_p)) if macro_p else 0.0,
        "macro_recall_dedup": float(np.mean(macro_r)) if macro_r else 0.0,
        "macro_f1_dedup": float(np.mean(macro_f1)) if macro_f1 else 0.0,
        "raw_region_assignment_precision": safe_div(raw_hits, raw_total),
        "total_pred_dedup": total_pred,
        "total_gold": total_gold,
        "total_hits_dedup": total_hits,
        "expert_nodes_with_vectors": int(assigner.build_stats["author_node_pairs"]),
        "paper_node_links_used": int(assigner.build_stats["paper_node_links_used"]),
    }

    write_tsv(out_dir / "metrics_summary.tsv", [metrics])
    write_tsv(out_dir / "per_task_metrics.tsv", per_task_rows)
    write_tsv(out_dir / "region_assignments.tsv", region_rows)
    write_tsv(out_dir / "edge_labels.tsv", edge_rows)
    write_tsv(out_dir / "oracle_cut_summary.tsv", oracle_rows)
    with (out_dir / "per_paper.jsonl").open("w", encoding="utf-8") as f:
        for row in paper_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    run_config = {
        "sample_jsonl": str(paths.sample_jsonl),
        "role_descriptions_jsonl": str(paths.role_descriptions_jsonl),
        "role_ids_tsv": str(paths.role_ids_tsv),
        "role_embeddings_npy": str(paths.role_embeddings_npy),
        "history_author_papers_tsv": str(paths.history_author_papers_tsv),
        "history_ids_tsv": str(paths.history_ids_tsv),
        "history_embeddings_npy": str(paths.history_embeddings_npy),
        "history_paper_fos_weights_tsv": str(paths.history_paper_fos_weights_tsv),
        "taxonomy_edges": args.taxonomy_edges,
        "top_c": args.top_c,
        "max_papers": args.max_papers,
        "assignment_region_score_mode": args.assignment_region_score_mode,
        "teacher_oracle_uses_groundtruth_team": True,
        "assignment_uses_groundtruth_team": False,
        "score_space": "raw_untrained_embedding_dot_product",
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
