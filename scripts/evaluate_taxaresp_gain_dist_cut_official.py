#!/usr/bin/env python3
"""Evaluate TaxaResp-GainCut and TaxaResp-DistCut on KDD Stage-1 splits.

The scorer intentionally matches the existing gpt-5-mini v3 untrained
TaxaResp-GainCut output: each node contributes its raw role/expert-node score
only when the selected expert is in that node's top-M candidate list; region
utility is the sum of those node contributions. The virtual root is a normal
scored node when it exists in the role-description JSONL.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_official_test_paths  # noqa: E402
from src.stage1_smoke_training import (  # noqa: E402
    Stage1Paths,
    Stage1Task,
    load_fos_name_to_id,
    load_tasks,
)


GPT5_MINI_MIN_TREE_TEST = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
)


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
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument("--distribution-temperature", type=float, default=0.05)
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument(
        "--methods",
        default="gaincut,distcut",
        help="Comma-separated subset of gaincut,distcut.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/taxaresp_gain_dist_cut_official_test_500_v3_gpt5mini_topm20_temp005",
    )
    return parser.parse_args()


def paths_from_args(args: argparse.Namespace) -> Stage1Paths:
    return Stage1Paths(
        sample_jsonl=Path(args.sample_jsonl),
        role_descriptions_jsonl=Path(args.role_descriptions_jsonl),
        role_ids_tsv=Path(args.role_ids_tsv),
        role_embeddings_npy=Path(args.role_embeddings),
        history_author_papers_tsv=Path(args.history_author_papers_tsv),
        history_ids_tsv=Path(args.history_ids_tsv),
        history_embeddings_npy=Path(args.history_embeddings),
        history_paper_fos_weights_tsv=Path(args.history_paper_fos_weights_tsv),
        expert_profile_dir=Path(args.expert_profile_dir),
        fos_map_tsv=Path(args.fos_map_tsv),
    )


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_role_rows_by_paper(path: Path) -> dict[str, list[dict]]:
    rows_by_paper: dict[str, list[dict]] = {}
    for row in iter_jsonl(path):
        paper_id = str(row.get("paper_id") or "")
        if paper_id:
            rows_by_paper.setdefault(paper_id, []).append(row)
    return rows_by_paper


def tree_nodes_and_edges(
    task: Stage1Task,
    role_rows: Sequence[dict],
) -> tuple[list[str], list[tuple[str, str]], dict[str, dict]]:
    row_by_node = {str(row.get("node_id")): row for row in role_rows}
    nodes = [node_id for node_id in task.node_ids if node_id in row_by_node]
    node_set = set(nodes)
    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    for node_id in nodes:
        row = row_by_node[node_id]
        for parent in row.get("tree_parent_node_ids") or []:
            parent_id = str(parent)
            edge = (parent_id, node_id)
            if parent_id in node_set and parent_id != node_id and edge not in seen_edges:
                seen_edges.add(edge)
                edges.append(edge)
    return nodes, edges, row_by_node


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if len(scores) <= k:
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def node_rankings(
    task: Stage1Task,
    assigner: UntrainedTaxonomyAssigner,
    top_m: int,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, int]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    valid_counts: dict[str, int] = {}
    for role_id, node_id in zip(task.role_record_ids, task.node_ids):
        query = assigner.role_query(role_id)
        cols, matrix = assigner.root_author_matrix() if node_id == "__root__" else assigner.node_author_matrix(node_id)
        valid_counts[node_id] = int(len(cols))
        if len(cols) == 0:
            rankings[node_id] = []
            continue
        scores = matrix @ query
        selected = top_indices(scores, min(top_m, len(scores)))
        rankings[node_id] = [
            (assigner.author_ids[int(cols[int(idx)])], float(scores[int(idx)]))
            for idx in selected
        ]
    return rankings, valid_counts


def score_distribution(ranking: Sequence[tuple[str, float]], temperature: float) -> dict[str, float]:
    if not ranking:
        return {}
    temp = max(float(temperature), 1e-6)
    vals = np.asarray([score for _, score in ranking], dtype=np.float64) / temp
    vals -= float(vals.max())
    probs = np.exp(vals)
    total = float(probs.sum())
    if total <= 0.0:
        return {}
    probs /= total
    return {expert_id: float(prob) for (expert_id, _), prob in zip(ranking, probs)}


def js_divergence(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    out = 0.0
    for key in keys:
        pv = float(left.get(key, 0.0))
        qv = float(right.get(key, 0.0))
        mv = 0.5 * (pv + qv)
        if pv > 0.0:
            out += 0.5 * pv * math.log(pv / mv, 2)
        if qv > 0.0:
            out += 0.5 * qv * math.log(qv / mv, 2)
    return out


def connected_components(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    cut_set: set[tuple[str, str]],
) -> list[list[str]]:
    adj = {node_id: [] for node_id in nodes}
    for parent, child in edges:
        if (parent, child) in cut_set or (child, parent) in cut_set:
            continue
        adj.setdefault(parent, []).append(child)
        adj.setdefault(child, []).append(parent)

    seen: set[str] = set()
    regions: list[list[str]] = []
    for start in nodes:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        region: list[str] = []
        while stack:
            current = stack.pop()
            region.append(current)
            for neighbor in adj.get(current, []):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        regions.append(region)
    return regions


def region_expert_score(
    region: Sequence[str],
    expert_id: str,
    rankings: Mapping[str, Sequence[tuple[str, float]]],
) -> float:
    total = 0.0
    for node_id in region:
        total += dict(rankings.get(node_id, [])).get(expert_id, 0.0)
    return total


def score_regions(
    regions: Sequence[Sequence[str]],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    candidate_pool: Sequence[str],
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    experts = sorted(set(candidate_pool))
    for region in regions:
        out.append({expert_id: region_expert_score(region, expert_id, rankings) for expert_id in experts})
    return out


def assign_region_owners(region_scores: Sequence[Mapping[str, float]]) -> list[tuple[int, str, float]]:
    expert_ids = sorted({expert_id for scores in region_scores for expert_id in scores})
    if not region_scores or not expert_ids:
        return []
    expert_to_col = {expert_id: idx for idx, expert_id in enumerate(expert_ids)}
    matrix = np.full((len(region_scores), len(expert_ids)), -1.0e9, dtype=np.float64)
    for region_idx, scores in enumerate(region_scores):
        for expert_id, score in scores.items():
            matrix[region_idx, expert_to_col[expert_id]] = float(score)
    row_ind, col_ind = linear_sum_assignment(matrix, maximize=True)
    assigned: list[tuple[int, str, float]] = []
    for row, col in zip(row_ind, col_ind):
        score = float(matrix[int(row), int(col)])
        if score <= -1.0e8:
            continue
        assigned.append((int(row), expert_ids[int(col)], score))
    return assigned


def assignment_objective(
    regions: Sequence[Sequence[str]],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    candidate_pool: Sequence[str],
) -> tuple[float, list[tuple[int, str, float]]]:
    selected = assign_region_owners(score_regions(regions, rankings, candidate_pool))
    return float(sum(score for _, _, score in selected)), selected


def gaincut_edges(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    candidate_pool: Sequence[str],
    target_regions: int,
) -> list[tuple[str, str, float]]:
    target_cuts = max(0, min(target_regions - 1, len(edges)))
    cuts: list[tuple[str, str, float]] = []
    cut_pairs: set[tuple[str, str]] = set()
    for _ in range(target_cuts):
        current_regions = connected_components(nodes, edges, cut_pairs)
        current_obj, _ = assignment_objective(current_regions, rankings, candidate_pool)
        best_key: tuple[float, float, str, str] | None = None
        best_cut: tuple[str, str, float] | None = None
        for parent, child in edges:
            if (parent, child) in cut_pairs:
                continue
            candidate_pairs = set(cut_pairs)
            candidate_pairs.add((parent, child))
            candidate_regions = connected_components(nodes, edges, candidate_pairs)
            if len(candidate_regions) <= len(current_regions):
                continue
            candidate_obj, _ = assignment_objective(candidate_regions, rankings, candidate_pool)
            gain = candidate_obj - current_obj
            key = (gain, candidate_obj, parent, child)
            if best_key is None or key > best_key:
                best_key = key
                best_cut = (parent, child, gain)
        if best_cut is None:
            break
        cuts.append(best_cut)
        cut_pairs.add((best_cut[0], best_cut[1]))
    return cuts


def distcut_edges(
    edges: Sequence[tuple[str, str]],
    distributions: Mapping[str, Mapping[str, float]],
    target_regions: int,
) -> list[tuple[str, str, float]]:
    scored = [
        (parent, child, js_divergence(distributions.get(parent, {}), distributions.get(child, {})))
        for parent, child in edges
    ]
    target_cuts = max(0, min(target_regions - 1, len(scored)))
    if target_cuts == 0:
        return []
    selected = sorted(scored, key=lambda item: (item[2], item[0], item[1]), reverse=True)[:target_cuts]
    root_edges = [edge for edge in scored if edge[0] == "__root__"]
    if root_edges and len(selected) == len(root_edges) and all(edge[0] == "__root__" for edge in selected):
        replacement = next((edge for edge in sorted(scored, key=lambda item: item[2], reverse=True) if edge not in selected), None)
        if replacement is not None:
            selected[-1] = replacement
    return selected


def method_metrics(
    method: str,
    task: Stage1Task,
    target_regions: int,
    regions: Sequence[Sequence[str]],
    selected: Sequence[tuple[int, str, float]],
    objective_score: float,
    valid_counts: Mapping[str, int],
    cut_scores: Sequence[float],
    candidate_pool_size: int,
) -> dict[str, object]:
    gold = set(task.author_ids)
    pred_raw = [expert_id for _, expert_id, _ in selected]
    pred_dedup = sorted(set(pred_raw))
    hits = len(gold & set(pred_dedup))
    precision = safe_div(hits, len(pred_dedup))
    recall = safe_div(hits, len(gold))
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    return {
        "method": method,
        "paper_id": task.paper_id,
        "gold_team_size": len(gold),
        "target_regions": target_regions,
        "region_count": len(regions),
        "pred_size_raw": len(pred_raw),
        "pred_size_dedup": len(pred_dedup),
        "hits_dedup": hits,
        "precision_dedup": f"{precision:.8g}",
        "recall_dedup": f"{recall:.8g}",
        "f1_dedup": f"{f1:.8g}",
        "objective_score": f"{objective_score:.10g}",
        "mean_cut_score": f"{(sum(cut_scores) / len(cut_scores)) if cut_scores else 0.0:.10g}",
        "skip_reason": "",
        "gold_author_ids": ",".join(task.author_ids),
        "pred_author_ids_raw": ",".join(pred_raw),
        "pred_author_ids_dedup": ",".join(pred_dedup),
        "candidate_pool_size": candidate_pool_size,
        "nodes_with_any_valid_candidate": sum(1 for value in valid_counts.values() if value > 0),
    }


def summarize(
    split_name: str,
    method: str,
    rows: Sequence[Mapping[str, object]],
    *,
    papers: int,
    candidate_top_m: int,
    candidate_authors: int,
    task_nodes: int,
    link_mode: str,
    node_weight_mode: str,
    expert_nodes_with_vectors: int,
    paper_node_links_used: int,
) -> dict[str, object]:
    hits = sum(int(row["hits_dedup"]) for row in rows)
    pred = sum(int(row["pred_size_dedup"]) for row in rows)
    gold = sum(int(row["gold_team_size"]) for row in rows)
    precision_values = [float(row["precision_dedup"]) for row in rows]
    recall_values = [float(row["recall_dedup"]) for row in rows]
    f1_values = [float(row["f1_dedup"]) for row in rows]
    micro_p = safe_div(hits, pred)
    micro_r = safe_div(hits, gold)
    micro_f1 = safe_div(2.0 * micro_p * micro_r, micro_p + micro_r)
    return {
        "split": split_name,
        "method": method,
        "papers": papers,
        "skipped_papers": 0,
        "candidate_top_m": candidate_top_m,
        "candidate_authors": candidate_authors,
        "task_nodes": task_nodes,
        "link_mode": link_mode,
        "node_weight_mode": node_weight_mode,
        "micro_precision_dedup": micro_p,
        "micro_recall_dedup": micro_r,
        "micro_f1_dedup": micro_f1,
        "macro_precision_dedup": float(np.mean(precision_values)) if precision_values else 0.0,
        "macro_recall_dedup": float(np.mean(recall_values)) if recall_values else 0.0,
        "macro_f1_dedup": float(np.mean(f1_values)) if f1_values else 0.0,
        "avg_pred_size_dedup": safe_div(pred, len(rows)),
        "total_pred_dedup": pred,
        "total_gold": gold,
        "total_hits_dedup": hits,
        "expert_nodes_with_vectors": expert_nodes_with_vectors,
        "paper_node_links_used": paper_node_links_used,
    }


def main() -> None:
    args = parse_args()
    methods = {item.strip().lower() for item in str(args.methods).split(",") if item.strip()}
    allowed = {"gaincut", "distcut"}
    unknown = methods - allowed
    if unknown:
        raise SystemExit(f"unknown methods: {','.join(sorted(unknown))}")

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

    per_task_by_method: dict[str, list[dict[str, object]]] = {
        "TaxaResp-GainCut": [],
        "TaxaResp-DistCut": [],
    }
    edge_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []

    for task_idx, task in enumerate(tasks, start=1):
        if task_idx % 25 == 0:
            print(f"eval_progress tasks={task_idx}/{len(tasks)}", flush=True)
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(task, role_rows)
        target_regions = max(1, min(len(task.author_ids), len(nodes)))
        rankings, valid_counts = node_rankings(task, assigner, args.candidate_top_m)
        candidate_pool = sorted({expert_id for ranking in rankings.values() for expert_id, _ in ranking})
        distributions = {
            node_id: score_distribution(ranking, args.distribution_temperature)
            for node_id, ranking in rankings.items()
        }

        method_cuts: dict[str, list[tuple[str, str, float]]] = {}
        if "gaincut" in methods:
            method_cuts["TaxaResp-GainCut"] = gaincut_edges(nodes, edges, rankings, candidate_pool, target_regions)
        if "distcut" in methods:
            method_cuts["TaxaResp-DistCut"] = distcut_edges(edges, distributions, target_regions)

        for method, cuts in method_cuts.items():
            cut_pairs = {(parent, child) for parent, child, _ in cuts}
            regions = connected_components(nodes, edges, cut_pairs)
            objective_score, selected = assignment_objective(regions, rankings, candidate_pool)
            per_task_by_method[method].append(
                method_metrics(
                    method,
                    task,
                    target_regions,
                    regions,
                    selected,
                    objective_score,
                    valid_counts,
                    [score for _, _, score in cuts],
                    len(candidate_pool),
                )
            )

            cut_score_by_edge = {(parent, child): score for parent, child, score in cuts}
            for parent, child in edges:
                parent_row = row_by_node.get(parent, {})
                child_row = row_by_node.get(child, {})
                edge_rows.append(
                    {
                        "method": method,
                        "paper_id": task.paper_id,
                        "parent_node_id": parent,
                        "parent_node_name": parent_row.get("node_name", parent),
                        "child_node_id": child,
                        "child_node_name": child_row.get("node_name", child),
                        "label_cut": int((parent, child) in cut_pairs),
                        "cut_score": f"{cut_score_by_edge.get((parent, child), 0.0):.10g}",
                        "skip_reason": "",
                    }
                )

            owner_by_region = {region_idx: (expert_id, score) for region_idx, expert_id, score in selected}
            for region_idx, region in enumerate(regions):
                assigned_author, region_score = owner_by_region.get(region_idx, ("", 0.0))
                region_rows.append(
                    {
                        "method": method,
                        "paper_id": task.paper_id,
                        "region_idx": region_idx,
                        "assigned_author_id": assigned_author,
                        "region_score": f"{region_score:.10g}",
                        "is_gold": int(assigned_author in set(task.author_ids)),
                        "node_ids": ",".join(region),
                        "node_names": " | ".join(str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in region),
                    }
                )

    summary_rows = [
        summarize(
            "official_test",
            method,
            rows,
            papers=len(tasks),
            candidate_top_m=args.candidate_top_m,
            candidate_authors=len(assigner.author_ids),
            task_nodes=sum(len(task.node_ids) for task in tasks),
            link_mode="minimal_tree",
            node_weight_mode="unweighted",
            expert_nodes_with_vectors=int(assigner.build_stats.get("author_node_pairs", 0)),
            paper_node_links_used=int(assigner.build_stats.get("paper_node_links_used", 0)),
        )
        for method, rows in per_task_by_method.items()
        if rows
    ]

    write_tsv(out_dir / "metrics_summary.tsv", summary_rows)
    for method, rows in per_task_by_method.items():
        if not rows:
            continue
        slug = method.lower().replace("taxaresp-", "taxaresp_").replace("cut", "cut")
        write_tsv(out_dir / f"{slug}_per_task_metrics.tsv", rows)
    write_tsv(out_dir / "edge_labels.tsv", edge_rows)
    write_tsv(out_dir / "region_assignments.tsv", region_rows)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "sample_jsonl": str(paths.sample_jsonl),
                "role_descriptions_jsonl": str(paths.role_descriptions_jsonl),
                "role_ids_tsv": str(paths.role_ids_tsv),
                "role_embeddings_npy": str(paths.role_embeddings_npy),
                "history_author_papers_tsv": str(paths.history_author_papers_tsv),
                "history_ids_tsv": str(paths.history_ids_tsv),
                "history_embeddings_npy": str(paths.history_embeddings_npy),
                "history_paper_fos_weights_tsv": str(paths.history_paper_fos_weights_tsv),
                "taxonomy_edges": args.taxonomy_edges,
                "candidate_top_m": args.candidate_top_m,
                "distribution_temperature": args.distribution_temperature,
                "max_papers": args.max_papers,
                "methods": sorted(methods),
                "scoring": "top-M raw untrained role/expert-node score sum; root node included when present",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
