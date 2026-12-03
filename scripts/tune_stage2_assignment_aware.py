#!/usr/bin/env python3
"""Tune assignment-aware Stage-2 joint inference on the external 2018 dev split."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_full_node_assignment import load_model as load_stage1_model  # noqa: E402
from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_stage1_trained_topm_union import TrainedTopMUnionEvaluator  # noqa: E402
from scripts.evaluate_stage2_cut_classifier_official import (  # noqa: E402
    ProjectedTaxonomyAssigner,
    parse_float_grid,
    rank_assigned_owners,
)
from scripts.evaluate_taxaresp_gain_dist_cut_official import (  # noqa: E402
    node_rankings,
    tree_nodes_and_edges,
)
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import write_tsv  # noqa: E402
from scripts.train_stage1 import canonical_dev_paths  # noqa: E402
from src.stage1_smoke_training import Stage1Dataset, Stage1Paths, choose_device  # noqa: E402
from src.stage2_assignment_aware import (  # noqa: E402
    enumerate_partition_candidates,
    select_joint_candidate,
)
from src.stage2_cut_training import predict_stage2_cut_edges  # noqa: E402


GPT5_MINI_MIN_TREE_DEV = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_dev_500_v3_retrieval_gpt5mini"
)
DEFAULT_MODEL_DIR = Path(
    "outputs/stage2_training/hybrid_tree_clean_train5000_gpt5mini_untrained_seed13"
)
DEFAULT_STAGE1_CHECKPOINT = Path(
    "outputs/stage1_training/"
    "minimal_tree_v3_gpt5mini_role_only_lse_mil_pu_v7_uniform_trainpool_cached_connector_"
    "max_lr3e-5_reg1e-2/checkpoints/checkpoint_epoch_0008.pt"
)


def parse_eta_grid(text: str) -> tuple[float, ...]:
    values = tuple(sorted({float(item.strip()) for item in text.split(",") if item.strip()}))
    if not values or any(value < 0.0 for value in values):
        raise argparse.ArgumentTypeError("eta grid must contain non-negative values")
    if 0.0 not in values:
        values = (0.0, *values)
    return values


def parse_args() -> argparse.Namespace:
    defaults = canonical_dev_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_DEV / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_DEV / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_DEV / "role_description_embeddings.npy"))
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument("--history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--stage1-checkpoint", default=str(DEFAULT_STAGE1_CHECKPOINT))
    parser.add_argument(
        "--eta-grid",
        type=parse_eta_grid,
        default=parse_eta_grid("0,0.01,0.02,0.05,0.1,0.2,0.5,1,2"),
    )
    parser.add_argument("--beam-size", type=int, default=256)
    parser.add_argument(
        "--extra-thresholds",
        type=parse_float_grid,
        default=parse_float_grid("0.3,0.4,0.5,0.6,0.7"),
    )
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument(
        "--selection-metric",
        choices=("micro_f1_dedup", "macro_f1_dedup"),
        default="micro_f1_dedup",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--out-dir",
        default="outputs/stage2_training/hybrid_tree_clean_assignment_aware_v7_dev_eta_tuning",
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


def task_metrics(
    *,
    task,
    eta: float,
    candidate,
    candidate_count: int,
    candidate_pool_size: int,
    node_names: Mapping[str, str],
) -> dict[str, object]:
    gold = set(task.author_ids)
    selected = list(candidate.selected)
    ranked = rank_assigned_owners(selected)
    pred_raw = [expert_id for _, expert_id, _ in selected]
    pred = set(pred_raw)
    hits = len(pred & gold)
    precision = safe_div(hits, len(pred))
    recall = safe_div(hits, len(gold))
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    row: dict[str, object] = {
        "paper_id": task.paper_id,
        "eta": eta,
        "gold_team_size": len(gold),
        "pred_region_count": candidate.region_count,
        "pred_size_dedup": len(pred),
        "hits_dedup": hits,
        "precision_dedup": precision,
        "recall_dedup": recall,
        "f1_dedup": f1,
        "cut_log_likelihood": candidate.cut_log_likelihood,
        "assignment_objective": candidate.assignment_score,
        "joint_score": candidate.joint_score(eta),
        "map_hamming_distance": candidate.map_hamming_distance,
        "joint_candidate_count": candidate_count,
        "candidate_pool_size": candidate_pool_size,
        "gold_author_ids": ",".join(task.author_ids),
        "pred_author_ids": ",".join(sorted(pred)),
        "cut_edges": " ; ".join(f"{parent}->{child}" for parent, child in candidate.cut_pairs),
        "cut_edge_names": " ; ".join(
            f"{node_names.get(parent, parent)} -> {node_names.get(child, child)}"
            for parent, child in candidate.cut_pairs
        ),
        "regions": " || ".join(",".join(region) for region in candidate.regions),
        "region_names": " || ".join(
            " | ".join(node_names.get(node_id, node_id) for node_id in region)
            for region in candidate.regions
        ),
        "region_assignments": " ; ".join(
            f"r{region_idx}:{expert_id}:{score:.8g}:"
            + "|".join(
                node_names.get(node_id, node_id)
                for node_id in candidate.regions[region_idx]
            )
            for region_idx, expert_id, score in selected
        ),
    }
    for k in (2, 5, 10):
        top_ids = {expert_id for expert_id, _, _ in ranked[:k]}
        top_hits = len(top_ids & gold)
        top_precision = safe_div(top_hits, k)
        top_recall = safe_div(top_hits, len(gold))
        row[f"hits_at_{k}"] = top_hits
        row[f"precision_at_{k}"] = top_precision
        row[f"recall_at_{k}"] = top_recall
        row[f"f1_at_{k}"] = safe_div(
            2.0 * top_precision * top_recall,
            top_precision + top_recall,
        )
    return row


def summarize(eta: float, rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    hits = sum(int(row["hits_dedup"]) for row in rows)
    pred = sum(int(row["pred_size_dedup"]) for row in rows)
    gold = sum(int(row["gold_team_size"]) for row in rows)
    micro_p = safe_div(hits, pred)
    micro_r = safe_div(hits, gold)
    result: dict[str, object] = {
        "eta": eta,
        "papers": len(rows),
        "micro_precision_dedup": micro_p,
        "micro_recall_dedup": micro_r,
        "micro_f1_dedup": safe_div(2.0 * micro_p * micro_r, micro_p + micro_r),
        "macro_precision_dedup": float(np.mean([float(row["precision_dedup"]) for row in rows])),
        "macro_recall_dedup": float(np.mean([float(row["recall_dedup"]) for row in rows])),
        "macro_f1_dedup": float(np.mean([float(row["f1_dedup"]) for row in rows])),
        "avg_pred_region_count": float(np.mean([int(row["pred_region_count"]) for row in rows])),
        "avg_gold_team_size": float(np.mean([int(row["gold_team_size"]) for row in rows])),
        "total_pred_dedup": pred,
        "total_gold": gold,
        "total_hits_dedup": hits,
        "changed_partition_papers": sum(int(row["map_hamming_distance"]) > 0 for row in rows),
        "avg_map_hamming_distance": float(np.mean([int(row["map_hamming_distance"]) for row in rows])),
        "avg_cut_log_likelihood": float(np.mean([float(row["cut_log_likelihood"]) for row in rows])),
        "avg_assignment_objective": float(np.mean([float(row["assignment_objective"]) for row in rows])),
        "avg_joint_candidate_count": float(np.mean([int(row["joint_candidate_count"]) for row in rows])),
    }
    for k in (2, 5, 10):
        result[f"macro_precision_at_{k}"] = float(np.mean([float(row[f"precision_at_{k}"]) for row in rows]))
        result[f"macro_recall_at_{k}"] = float(np.mean([float(row[f"recall_at_{k}"]) for row in rows]))
        result[f"macro_f1_at_{k}"] = float(np.mean([float(row[f"f1_at_{k}"]) for row in rows]))
        result[f"hits_at_{k}"] = sum(int(row[f"hits_at_{k}"]) for row in rows)
        result[f"papers_with_fewer_than_{k}_predictions"] = sum(
            int(row["pred_size_dedup"]) < k for row in rows
        )
    return result


def main() -> None:
    args = parse_args()
    if args.beam_size < 1:
        raise SystemExit("--beam-size must be at least 1")
    paths = paths_from_args(args)
    model_dir = Path(args.model_dir)
    checkpoint = Path(args.checkpoint) if args.checkpoint else model_dir / "best_model.pt"
    stage1_checkpoint = Path(args.stage1_checkpoint)
    model_config_path = model_dir / "run_config.json"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    required = [*asdict(paths).values(), Path(args.taxonomy_edges), checkpoint, stage1_checkpoint, model_config_path]
    missing = [str(path) for path in required if path and not Path(path).exists()]
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    model_run_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    train_config = model_run_config["config"]
    model_type = str(train_config.get("model_type", "mlp"))
    edge_rows = predict_stage2_cut_edges(
        role_descriptions_jsonl=paths.role_descriptions_jsonl,
        role_ids_tsv=paths.role_ids_tsv,
        role_embeddings_npy=paths.role_embeddings_npy,
        checkpoint_path=checkpoint,
        model_type=model_type,
        hidden_dim=int(train_config["hidden_dim"]),
        tree_passes=int(train_config.get("tree_passes", 1)),
        dropout=float(train_config["dropout"]),
        batch_size=args.batch_size,
        device_name=args.device,
        threshold=0.5,
    )
    edge_scores_by_paper: dict[str, dict[tuple[str, str], float]] = {}
    for row in edge_rows:
        edge_scores_by_paper.setdefault(str(row["paper_id"]), {})[
            (str(row["parent_node_id"]), str(row["child_node_id"]))
        ] = float(row["pred_score"])

    dataset = Stage1Dataset(
        paths,
        max_papers=args.max_papers,
        node_link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        taxonomy_edges=Path(args.taxonomy_edges),
    )
    device = choose_device(args.device)
    stage1_model = load_stage1_model(stage1_checkpoint, dataset.input_dim, device)
    assigner = ProjectedTaxonomyAssigner(TrainedTopMUnionEvaluator(dataset, stage1_model, device))
    role_rows_by_paper: dict[str, list[dict]] = {}
    with paths.role_descriptions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            role_rows_by_paper.setdefault(str(row["paper_id"]), []).append(row)

    per_task_by_eta: dict[float, list[dict[str, object]]] = {eta: [] for eta in args.eta_grid}
    for task_idx, task in enumerate(dataset.tasks, start=1):
        nodes, edges, row_by_node = tree_nodes_and_edges(
            task,
            role_rows_by_paper.get(task.paper_id, []),
        )
        node_weights = {
            node_id: max(0.0, float(row_by_node.get(node_id, {}).get("node_weight", 1.0)))
            for node_id in nodes
        }
        node_names = {
            node_id: str(row_by_node.get(node_id, {}).get("node_name", node_id))
            for node_id in nodes
        }
        probabilities = edge_scores_by_paper.get(task.paper_id, {})
        rankings, _ = node_rankings(task, assigner, args.candidate_top_m)
        candidate_pool = sorted({expert_id for ranking in rankings.values() for expert_id, _ in ranking})
        candidates = enumerate_partition_candidates(
            nodes=nodes,
            edges=edges,
            probabilities=probabilities,
            rankings=rankings,
            candidate_pool=candidate_pool,
            node_weights=node_weights,
            beam_size=args.beam_size,
            extra_thresholds=args.extra_thresholds,
        )
        for eta in args.eta_grid:
            candidate = select_joint_candidate(candidates, eta=eta)
            per_task_by_eta[eta].append(
                task_metrics(
                    task=task,
                    eta=eta,
                    candidate=candidate,
                    candidate_count=len(candidates),
                    candidate_pool_size=len(candidate_pool),
                    node_names=node_names,
                )
            )
        if args.progress_every > 0 and (
            task_idx % args.progress_every == 0 or task_idx == len(dataset.tasks)
        ):
            print(f"assignment_tune_progress tasks={task_idx}/{len(dataset.tasks)}", flush=True)

    summary_rows = [summarize(eta, per_task_by_eta[eta]) for eta in args.eta_grid]
    best_row = max(
        summary_rows,
        key=lambda row: (
            float(row[args.selection_metric]),
            float(row["macro_f1_dedup"]),
            -abs(float(row["avg_pred_region_count"]) - float(row["avg_gold_team_size"])),
            -float(row["eta"]),
        ),
    )
    best_eta = float(best_row["eta"])
    write_tsv(out_dir / "eta_grid_metrics.tsv", summary_rows)
    write_tsv(out_dir / "best_eta_per_task.tsv", per_task_by_eta[best_eta])
    write_tsv(
        out_dir / "all_eta_per_task.tsv",
        [row for eta in args.eta_grid for row in per_task_by_eta[eta]],
    )
    best_summary = {
        "selection_split": "external_2018_dev_500",
        "selection_metric": args.selection_metric,
        "best_eta": best_eta,
        "best_metrics": best_row,
    }
    (out_dir / "best_eta.json").write_text(
        json.dumps(best_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "paths": {key: str(value) for key, value in asdict(paths).items()},
                "model_dir": str(model_dir),
                "checkpoint": str(checkpoint),
                "stage1_checkpoint": str(stage1_checkpoint),
                "model_type": model_type,
                "eta_grid": list(args.eta_grid),
                "beam_size": args.beam_size,
                "extra_thresholds": list(args.extra_thresholds),
                "candidate_top_m": args.candidate_top_m,
                "selection_metric": args.selection_metric,
                "joint_objective": (
                    "mean edge Bernoulli log-likelihood + eta * node-weight-normalized "
                    "Hungarian region-owner utility"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(best_summary, ensure_ascii=False, indent=2), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
