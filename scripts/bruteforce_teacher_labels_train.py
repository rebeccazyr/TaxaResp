#!/usr/bin/env python3
"""Brute-force teacher cut labels for small Stage-1 minimal-tree samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.evaluate_stage1_trained_topm_union import load_model  # noqa: E402
from scripts.train_stage1 import canonical_train_paths  # noqa: E402
from src.stage1_smoke_training import (  # noqa: E402
    Stage1Paths,
    Stage1ProjectionModel,
    Stage1Task,
    load_fos_name_to_id,
    load_tasks,
)


GPT5_MINI_MIN_TREE_TRAIN = Path("outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini")
REGION_SCORE_MODES = ("mean_valid", "mean_all")


def parse_args() -> argparse.Namespace:
    defaults = canonical_train_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_TRAIN / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embeddings.npy"))
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument("--history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--stage1-checkpoint", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="unweighted",
    )
    parser.add_argument(
        "--expert-profile-mode",
        choices=("node_conditioned", "global"),
        default="node_conditioned",
    )
    parser.add_argument(
        "--region-score-mode",
        choices=REGION_SCORE_MODES,
        default="mean_valid",
        help=(
            "mean_valid averages over nodes where the expert has a profile; "
            "mean_all divides the same score sum by the full region size, so "
            "missing node support contributes zero coverage."
        ),
    )
    parser.add_argument("--max-papers", type=int, default=50)
    parser.add_argument(
        "--out-dir",
        default="outputs/bruteforce_teacher_labels/minimal_tree_train_50_gpt5mini_untrained",
    )
    parser.add_argument(
        "--max-combinations",
        type=int,
        default=0,
        help="Skip a paper if its C(M-1,K-1) exceeds this value. Use 0 for no limit.",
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


def iter_jsonl(path: Path):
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


def connected_components(nodes: Sequence[str], edges: Sequence[tuple[str, str]], cut_set: set[tuple[str, str]]) -> list[list[str]]:
    adj = {node_id: [] for node_id in nodes}
    for parent, child in edges:
        if (parent, child) in cut_set or (child, parent) in cut_set:
            continue
        adj[parent].append(child)
        adj[child].append(parent)

    seen: set[str] = set()
    comps: list[list[str]] = []
    for start in nodes:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[str] = []
        while stack:
            current = stack.pop()
            comp.append(current)
            for neighbor in adj[current]:
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        comps.append(comp)
    return comps


def region_expert_score(
    region: Sequence[str],
    expert_id: str,
    scores: Mapping[tuple[str, str], float],
    score_mode: str = "mean_valid",
) -> float:
    if score_mode not in REGION_SCORE_MODES:
        raise ValueError(f"unsupported region score mode: {score_mode}")
    vals = [scores[(node_id, expert_id)] for node_id in region if (node_id, expert_id) in scores]
    if not vals:
        return -math.inf
    denominator = len(vals) if score_mode == "mean_valid" else len(region)
    return float(sum(vals) / denominator)


def best_assignment_score(
    regions: Sequence[Sequence[str]],
    team: Sequence[str],
    scores: Mapping[tuple[str, str], float],
    region_score_mode: str = "mean_valid",
) -> tuple[float, dict[int, str] | None, dict[int, float] | None]:
    k = len(regions)
    cost = np.zeros((k, k), dtype=np.float64)
    score_cache: dict[tuple[int, int], float] = {}
    for region_idx, region in enumerate(regions):
        for expert_idx, expert_id in enumerate(team):
            score = region_expert_score(
                region,
                expert_id,
                scores,
                score_mode=region_score_mode,
            )
            score_cache[(region_idx, expert_idx)] = score
            cost[region_idx, expert_idx] = -score if score != -math.inf else 1.0e9

    row_ind, col_ind = linear_sum_assignment(cost)
    total = 0.0
    assignment: dict[int, str] = {}
    assignment_scores: dict[int, float] = {}
    for region_idx, expert_idx in zip(row_ind, col_ind):
        score = score_cache[(int(region_idx), int(expert_idx))]
        if score == -math.inf:
            return -math.inf, None, None
        total += score
        assignment[int(region_idx)] = team[int(expert_idx)]
        assignment_scores[int(region_idx)] = float(score)
    return float(total), assignment, assignment_scores


def teacher_labels_bruteforce(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    team: Sequence[str],
    scores: Mapping[tuple[str, str], float],
    region_score_mode: str = "mean_valid",
) -> tuple[frozenset[tuple[str, str]], dict[tuple[str, str], int], float, dict[int, str] | None, list[list[str]] | None, dict[int, float] | None]:
    k = len(team)
    if k < 1:
        raise ValueError("team must be non-empty")
    if k > len(nodes):
        labels = {edge: 0 for edge in edges}
        return frozenset(), labels, -math.inf, None, None, None

    if k == 1:
        j_value, assignment, assignment_scores = best_assignment_score(
            [list(nodes)],
            team,
            scores,
            region_score_mode=region_score_mode,
        )
        labels = {edge: 0 for edge in edges}
        return frozenset(), labels, j_value, assignment, [list(nodes)], assignment_scores

    best_j = -math.inf
    best_cut: set[tuple[str, str]] | None = None
    best_assignment: dict[int, str] | None = None
    best_regions: list[list[str]] | None = None
    best_assignment_scores: dict[int, float] | None = None

    for cut in itertools.combinations(edges, k - 1):
        cut_set = set(cut)
        regions = connected_components(nodes, edges, cut_set)
        if len(regions) != k:
            continue
        j_value, assignment, assignment_scores = best_assignment_score(
            regions,
            team,
            scores,
            region_score_mode=region_score_mode,
        )
        if j_value > best_j:
            best_j = j_value
            best_cut = cut_set
            best_assignment = assignment
            best_regions = regions
            best_assignment_scores = assignment_scores

    if best_cut is None:
        best_cut = set()
    labels = {edge: int(edge in best_cut or (edge[1], edge[0]) in best_cut) for edge in edges}
    return frozenset(best_cut), labels, best_j, best_assignment, best_regions, best_assignment_scores


def tree_nodes_and_edges(role_rows: Sequence[dict]) -> tuple[list[str], list[tuple[str, str]], dict[str, dict]]:
    row_by_node = {str(row.get("node_id")): row for row in role_rows}
    nodes = [str(row.get("node_id")) for row in role_rows]
    node_set = set(nodes)
    edges: list[tuple[str, str]] = []
    for row in role_rows:
        child = str(row.get("node_id"))
        for parent in row.get("tree_parent_node_ids") or []:
            parent_id = str(parent)
            if parent_id in node_set and child in node_set and parent_id != child:
                edges.append((parent_id, child))
    return nodes, edges, row_by_node


def task_node_expert_scores(
    task: Stage1Task,
    assigner: UntrainedTaxonomyAssigner,
    projection_model: Stage1ProjectionModel | None = None,
    device: torch.device | None = None,
) -> tuple[dict[tuple[str, str], float], dict[str, int]]:
    def normalized_mean(indices: Sequence[int], weights: np.ndarray | None = None) -> np.ndarray | None:
        if not indices:
            return None
        if weights is None:
            vector = assigner.history_embeddings[list(indices)].mean(axis=0)
        else:
            weight_sum = float(weights.sum())
            if weight_sum <= 0.0:
                return None
            vector = (assigner.history_embeddings[list(indices)] * weights[:, None]).sum(axis=0) / weight_sum
        vector = vector.astype(np.float32, copy=False)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            return None
        return vector / norm

    raw_queries: list[np.ndarray] = []
    raw_experts: list[np.ndarray] = []
    pair_keys: list[tuple[str, str]] = []
    pair_query_indices: list[int] = []
    valid_counts: dict[str, int] = {}
    for role_id, node_id in zip(task.role_record_ids, task.node_ids):
        query = assigner.role_query(role_id)
        query_idx = len(raw_queries)
        raw_queries.append(query.astype(np.float32, copy=False))
        count = 0
        for author_id in task.author_ids:
            if (
                node_id == "__root__"
                or getattr(assigner, "expert_profile_mode", "node_conditioned")
                == "global"
            ):
                index_set = assigner.author_root_indices.get(author_id, set())
                vector = normalized_mean(sorted(index_set))
            else:
                index_weights = assigner.node_to_author_indices.get(node_id, {}).get(author_id, {})
                indices = sorted(index_weights)
                weights = np.asarray([index_weights[idx] for idx in indices], dtype=np.float32)
                vector = normalized_mean(indices, weights)
            if vector is None:
                continue
            pair_keys.append((node_id, author_id))
            pair_query_indices.append(query_idx)
            raw_experts.append(vector)
            count += 1
        valid_counts[node_id] = count

    if not pair_keys:
        return {}, valid_counts

    query_matrix = np.vstack(raw_queries).astype(np.float32, copy=False)
    expert_matrix = np.vstack(raw_experts).astype(np.float32, copy=False)
    if projection_model is not None:
        if device is None:
            raise ValueError("projection device is required with a Stage-1 checkpoint")
        with torch.no_grad():
            projected_queries = (
                F.normalize(
                    projection_model.role_proj(torch.from_numpy(query_matrix).to(device)),
                    dim=-1,
                )
                .cpu()
                .numpy()
            )
            projected_experts = (
                F.normalize(
                    projection_model.expert_proj(torch.from_numpy(expert_matrix).to(device)),
                    dim=-1,
                )
                .cpu()
                .numpy()
            )
    else:
        projected_queries = query_matrix
        projected_experts = expert_matrix

    scores = {
        pair_key: float(projected_experts[pair_idx] @ projected_queries[pair_query_indices[pair_idx]])
        for pair_idx, pair_key in enumerate(pair_keys)
    }
    return scores, valid_counts


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_from_args(args)

    missing = [str(path) for path in asdict(paths).values() if path and not Path(path).exists()]
    missing_taxonomy = not Path(args.taxonomy_edges).exists()
    missing_checkpoint = bool(args.stage1_checkpoint) and not Path(args.stage1_checkpoint).exists()
    if missing or missing_taxonomy or missing_checkpoint:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        if missing_taxonomy:
            print(f"missing_required_path: {args.taxonomy_edges}", file=sys.stderr)
        if missing_checkpoint:
            print(f"missing_required_path: {args.stage1_checkpoint}", file=sys.stderr)
        raise SystemExit(2)

    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    tasks = load_tasks(paths.sample_jsonl, paths.role_descriptions_jsonl, name_to_fos_id, max_papers=args.max_papers)
    role_rows_by_paper = load_role_rows_by_paper(paths.role_descriptions_jsonl)
    resolver = MinimalTreeResolver(load_child_to_parents(Path(args.taxonomy_edges)))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode=args.node_weight_mode,
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
        expert_profile_mode=args.expert_profile_mode,
    )
    device = torch.device(args.device)
    projection_model = (
        load_model(Path(args.stage1_checkpoint), assigner.input_dim, device)
        if args.stage1_checkpoint
        else None
    )

    summary_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []
    paper_jsonl_rows: list[dict[str, object]] = []

    for paper_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
        team = list(task.author_ids)
        combo_count = math.comb(len(edges), len(team) - 1) if 0 <= len(team) - 1 <= len(edges) else 0
        skip_reason = ""
        best_cut: frozenset[tuple[str, str]] = frozenset()
        labels: dict[tuple[str, str], int] = {edge: 0 for edge in edges}
        best_j = -math.inf
        assignment: dict[int, str] | None = None
        regions: list[list[str]] | None = None
        assignment_scores: dict[int, float] | None = None
        valid_counts: dict[str, int] = {}
        scores: dict[tuple[str, str], float] = {}

        if len(nodes) == 0:
            skip_reason = "missing_role_rows"
        elif len(edges) != max(0, len(nodes) - 1):
            skip_reason = "role_edges_do_not_form_tree"
        elif len(team) > len(nodes):
            skip_reason = "team_larger_than_node_count"
        elif args.max_combinations > 0 and combo_count > args.max_combinations:
            skip_reason = "too_many_combinations"
        else:
            scores, valid_counts = task_node_expert_scores(
                task,
                assigner,
                projection_model=projection_model,
                device=device,
            )
            best_cut, labels, best_j, assignment, regions, assignment_scores = teacher_labels_bruteforce(
                nodes=nodes,
                edges=edges,
                team=team,
                scores=scores,
                region_score_mode=args.region_score_mode,
            )
            if best_j == -math.inf:
                skip_reason = "all_cuts_invalid"

        for parent, child in edges:
            parent_row = row_by_node.get(parent, {})
            child_row = row_by_node.get(child, {})
            edge_rows.append(
                {
                    "paper_id": task.paper_id,
                    "parent_node_id": parent,
                    "parent_node_name": parent_row.get("node_name", ""),
                    "child_node_id": child,
                    "child_node_name": child_row.get("node_name", ""),
                    "label_cut": labels.get((parent, child), 0),
                    "best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
                    "skip_reason": skip_reason,
                }
            )

        if regions is not None and assignment is not None and assignment_scores is not None:
            for region_idx, region_nodes in enumerate(regions):
                assigned_author = assignment.get(region_idx, "")
                region_rows.append(
                    {
                        "paper_id": task.paper_id,
                        "region_idx": region_idx,
                        "assigned_author_id": assigned_author,
                        "region_score": f"{assignment_scores.get(region_idx, float('nan')):.10g}",
                        "node_ids": ",".join(region_nodes),
                        "node_names": " | ".join(str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in region_nodes),
                    }
                )

        cut_edges_json = [
            {
                "parent_node_id": parent,
                "child_node_id": child,
                "parent_node_name": row_by_node.get(parent, {}).get("node_name", ""),
                "child_node_name": row_by_node.get(child, {}).get("node_name", ""),
            }
            for parent, child in sorted(best_cut)
        ]
        paper_row = {
            "paper_index": paper_idx,
            "paper_id": task.paper_id,
            "team_size": len(team),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "combination_count": combo_count,
            "valid_node_expert_pairs": len(scores),
            "nodes_with_any_gold_candidate": sum(1 for count in valid_counts.values() if count > 0),
            "best_j": None if best_j == -math.inf else best_j,
            "skip_reason": skip_reason,
            "gold_author_ids": team,
            "cut_edges": cut_edges_json,
            "regions": [
                {
                    "region_idx": idx,
                    "assigned_author_id": assignment.get(idx, "") if assignment else "",
                    "score": assignment_scores.get(idx) if assignment_scores else None,
                    "node_ids": region,
                    "node_names": [str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in region],
                }
                for idx, region in enumerate(regions or [])
            ],
        }
        paper_jsonl_rows.append(paper_row)
        summary_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "team_size": len(team),
                "node_count": len(nodes),
                "edge_count": len(edges),
                "combination_count": combo_count,
                "best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
                "cut_count": len(best_cut),
                "valid_node_expert_pairs": len(scores),
                "nodes_with_any_gold_candidate": paper_row["nodes_with_any_gold_candidate"],
                "skip_reason": skip_reason,
            }
        )
        print(
            json.dumps(
                {
                    "paper_index": paper_idx,
                    "paper_id": task.paper_id,
                    "team_size": len(team),
                    "nodes": len(nodes),
                    "combinations": combo_count,
                    "best_j": None if best_j == -math.inf else round(best_j, 8),
                    "skip_reason": skip_reason,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    write_tsv(out_dir / "summary.tsv", summary_rows)
    write_tsv(out_dir / "edge_labels.tsv", edge_rows)
    write_tsv(out_dir / "region_assignments.tsv", region_rows)
    with (out_dir / "per_paper.jsonl").open("w", encoding="utf-8") as f:
        for row in paper_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    completed = [row for row in summary_rows if not row["skip_reason"]]
    invalid = [row for row in summary_rows if row["skip_reason"]]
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
        "link_mode": "minimal_tree",
        "node_weight_mode": args.node_weight_mode,
        "expert_profile_mode": args.expert_profile_mode,
        "region_score_mode": args.region_score_mode,
        "region_score_definition": (
            "sum of available node-expert scores divided by available-score count"
            if args.region_score_mode == "mean_valid"
            else "sum of available node-expert scores divided by full region node count; missing support is zero"
        ),
        "stage1_checkpoint": args.stage1_checkpoint,
        "stage1_checkpoint_sha256": (
            file_sha256(Path(args.stage1_checkpoint)) if args.stage1_checkpoint else ""
        ),
        "device": args.device,
        "score_space": (
            "stage1_projected_cosine" if args.stage1_checkpoint else "raw_untrained_embedding_dot_product"
        ),
        "root_scoring": "__root__ role embedding vs expert all-history mean embedding",
        "max_papers": args.max_papers,
        "max_combinations": args.max_combinations,
        "papers_requested": len(tasks),
        "papers_completed": len(completed),
        "papers_invalid_or_skipped": len(invalid),
        "total_combinations": sum(int(row["combination_count"]) for row in summary_rows if not row["skip_reason"]),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_config, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
