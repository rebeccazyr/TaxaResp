#!/usr/bin/env python3
"""Generate exact DP teacher cut labels for Stage-1 train papers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import (  # noqa: E402
    GPT5_MINI_MIN_TREE_TRAIN,
    REGION_SCORE_MODES,
    file_sha256,
    paths_from_args,
    task_node_expert_scores,
    tree_nodes_and_edges,
)
from scripts.compare_bruteforce_dp_teacher_labels_train import exact_owner_dp_teacher_labels  # noqa: E402
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.evaluate_stage1_trained_topm_union import load_model  # noqa: E402
from scripts.train_stage1 import canonical_train_paths  # noqa: E402
from src.stage1_smoke_training import load_fos_name_to_id, load_tasks  # noqa: E402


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
        "--region-score-mode",
        choices=REGION_SCORE_MODES,
        default="mean_valid",
        help=(
            "mean_valid averages over supported nodes; mean_all divides by "
            "the full region size so missing node support contributes zero."
        ),
    )
    parser.add_argument("--max-papers", type=int, default=5000)
    parser.add_argument(
        "--start-paper",
        type=int,
        default=1,
        help="One-based index of the first loaded task to process; useful for exact-DP sharding.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/dp_teacher_labels/minimal_tree_train_5000_gpt5mini_untrained",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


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


def format_node_names(node_ids: list[str], row_by_node: dict[str, dict]) -> str:
    return " | ".join(str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in node_ids)


def write_outputs(
    out_dir: Path,
    summary_rows: list[dict[str, object]],
    edge_rows: list[dict[str, object]],
    region_rows: list[dict[str, object]],
    cut_summary_rows: list[dict[str, object]],
    paper_jsonl_rows: list[dict[str, object]],
    run_config: dict[str, object],
) -> None:
    write_tsv(out_dir / "summary.tsv", summary_rows)
    write_tsv(out_dir / "edge_labels.tsv", edge_rows)
    write_tsv(out_dir / "region_assignments.tsv", region_rows)
    write_tsv(out_dir / "cut_summary.tsv", cut_summary_rows)
    with (out_dir / "per_paper.jsonl").open("w", encoding="utf-8") as f:
        for row in paper_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.start_paper < 1:
        raise SystemExit("--start-paper must be at least 1")
    if args.max_papers < 0:
        raise SystemExit("--max-papers must be non-negative")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_from_args(args)

    missing = [str(path) for path in paths.__dict__.values() if path and not Path(path).exists()]
    if not Path(args.taxonomy_edges).exists():
        missing.append(args.taxonomy_edges)
    if args.stage1_checkpoint and not Path(args.stage1_checkpoint).exists():
        missing.append(args.stage1_checkpoint)
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    load_limit = args.start_paper - 1 + args.max_papers if args.max_papers > 0 else 0
    loaded_tasks = load_tasks(
        paths.sample_jsonl,
        paths.role_descriptions_jsonl,
        name_to_fos_id,
        max_papers=load_limit,
    )
    tasks = loaded_tasks[args.start_paper - 1 :]
    if args.max_papers > 0:
        tasks = tasks[: args.max_papers]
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
    cut_summary_rows: list[dict[str, object]] = []
    paper_jsonl_rows: list[dict[str, object]] = []

    for paper_idx, task in enumerate(tasks, start=args.start_paper):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
        combo_count = math.comb(len(edges), len(task.author_ids) - 1) if 0 <= len(task.author_ids) - 1 <= len(edges) else 0
        skip_reason = ""
        best_j = -math.inf
        labels = {edge: 0 for edge in edges}
        cut_edges: frozenset[tuple[str, str]] = frozenset()
        regions = ()
        state_count_total = 0
        state_count_max_node = 0
        root_state_count = 0
        valid_node_expert_pairs = 0
        nodes_with_any_gold_candidate = 0

        if not nodes:
            skip_reason = "missing_role_rows"
        elif len(edges) != max(0, len(nodes) - 1):
            skip_reason = "role_edges_do_not_form_tree"
        elif len(task.author_ids) > len(nodes):
            skip_reason = "team_larger_than_node_count"
        else:
            scores, valid_counts = task_node_expert_scores(
                task,
                assigner,
                projection_model=projection_model,
                device=device,
            )
            valid_node_expert_pairs = len(scores)
            nodes_with_any_gold_candidate = sum(1 for count in valid_counts.values() if count > 0)
            dp = exact_owner_dp_teacher_labels(
                nodes,
                edges,
                task.author_ids,
                scores,
                region_score_mode=args.region_score_mode,
            )
            best_j = dp.best_j
            labels = dp.labels
            cut_edges = dp.cut_edges
            regions = dp.regions
            state_count_total = dp.state_count_total
            state_count_max_node = dp.state_count_max_node
            root_state_count = dp.root_state_count
            if best_j == -math.inf:
                skip_reason = "all_cuts_invalid"

        cut_names: list[str] = []
        cut_ids: list[str] = []
        for parent, child in sorted(cut_edges):
            parent_name = str(row_by_node.get(parent, {}).get("node_name", parent))
            child_name = str(row_by_node.get(child, {}).get("node_name", child))
            cut_names.append(f"{parent_name} -> {child_name}")
            cut_ids.append(f"{parent}->{child}")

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

        region_json_rows: list[dict[str, object]] = []
        for region_idx, region in enumerate(regions):
            node_ids = sorted(region.node_ids)
            assigned_author = task.author_ids[region.expert_idx]
            node_names = [str(row_by_node.get(node_id, {}).get("node_name", node_id)) for node_id in node_ids]
            region_rows.append(
                {
                    "paper_id": task.paper_id,
                    "region_idx": region_idx,
                    "assigned_author_id": assigned_author,
                    "region_score": f"{region.score:.10g}",
                    "node_ids": ",".join(node_ids),
                    "node_names": " | ".join(node_names),
                }
            )
            region_json_rows.append(
                {
                    "region_idx": region_idx,
                    "assigned_author_id": assigned_author,
                    "score": region.score,
                    "node_ids": node_ids,
                    "node_names": node_names,
                }
            )

        summary_row = {
            "paper_index": paper_idx,
            "paper_id": task.paper_id,
            "team_size": len(task.author_ids),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "combination_count": combo_count,
            "best_j": "" if best_j == -math.inf else f"{best_j:.10g}",
            "cut_count": len(cut_edges),
            "valid_node_expert_pairs": valid_node_expert_pairs,
            "nodes_with_any_gold_candidate": nodes_with_any_gold_candidate,
            "dp_root_state_count": root_state_count,
            "dp_state_count_total": state_count_total,
            "dp_state_count_max_node": state_count_max_node,
            "skip_reason": skip_reason,
        }
        summary_rows.append(summary_row)
        cut_summary_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "team_size": len(task.author_ids),
                "node_count": len(nodes),
                "best_j": summary_row["best_j"],
                "cut_edges_names": " ; ".join(cut_names),
                "cut_edges_ids": " ; ".join(cut_ids),
                "skip_reason": skip_reason,
            }
        )
        paper_jsonl_rows.append(
            {
                "paper_index": paper_idx,
                "paper_id": task.paper_id,
                "team_size": len(task.author_ids),
                "node_count": len(nodes),
                "edge_count": len(edges),
                "combination_count": combo_count,
                "best_j": None if best_j == -math.inf else best_j,
                "skip_reason": skip_reason,
                "gold_author_ids": task.author_ids,
                "cut_edges": [
                    {
                        "parent_node_id": parent,
                        "child_node_id": child,
                        "parent_node_name": row_by_node.get(parent, {}).get("node_name", ""),
                        "child_node_name": row_by_node.get(child, {}).get("node_name", ""),
                    }
                    for parent, child in sorted(cut_edges)
                ],
                "regions": region_json_rows,
            }
        )

        processed_count = paper_idx - args.start_paper + 1
        if args.progress_every > 0 and (
            processed_count == 1
            or processed_count % args.progress_every == 0
            or processed_count == len(tasks)
        ):
            print(
                json.dumps(
                    {
                        "paper_index": paper_idx,
                        "papers_in_shard": len(tasks),
                        "paper_id": task.paper_id,
                        "team_size": len(task.author_ids),
                        "nodes": len(nodes),
                        "best_j": None if best_j == -math.inf else round(best_j, 8),
                        "skip_reason": skip_reason,
                        "dp_root_states": root_state_count,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    completed = [row for row in summary_rows if not row["skip_reason"]]
    skipped = [row for row in summary_rows if row["skip_reason"]]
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
        "method": "exact_owner_dp_pareto_state",
        "start_paper": args.start_paper,
        "max_papers": args.max_papers,
        "papers_requested": len(tasks),
        "papers_completed": len(completed),
        "papers_skipped": len(skipped),
        "skip_reasons": {reason: sum(1 for row in skipped if row["skip_reason"] == reason) for reason in sorted({row["skip_reason"] for row in skipped})},
        "total_combinations_equivalent": sum(int(row["combination_count"]) for row in completed),
    }
    write_outputs(out_dir, summary_rows, edge_rows, region_rows, cut_summary_rows, paper_jsonl_rows, run_config)
    print(json.dumps(run_config, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
