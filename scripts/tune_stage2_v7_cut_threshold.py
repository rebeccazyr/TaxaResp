#!/usr/bin/env python3
"""Tune one shared V7 Stage-2 cut threshold on the external 2018 dev split."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_full_node_assignment import load_model as load_stage1_model  # noqa: E402
from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_stage1_trained_topm_union import TrainedTopMUnionEvaluator  # noqa: E402
from scripts.evaluate_stage2_cut_classifier_official import (  # noqa: E402
    ProjectedTaxonomyAssigner,
    rank_assigned_owners,
)
from scripts.evaluate_taxaresp_gain_dist_cut_official import (  # noqa: E402
    assignment_objective,
    connected_components,
    node_rankings,
    tree_nodes_and_edges,
)
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_dev_paths  # noqa: E402
from src.stage1_smoke_training import (
    Stage1Dataset,
    Stage1Paths,
    choose_device,
    load_fos_name_to_id,
    load_tasks,
)  # noqa: E402
from src.stage2_cut_training import predict_stage2_cut_edges  # noqa: E402


GPT5_MINI_MIN_TREE_DEV = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_dev_500_v3_retrieval_gpt5mini"
)
DEFAULT_MODEL_DIRS = (
    "outputs/stage2_training/v7_epoch8_clean_seed13/tree_enhanced_clean,"
    "outputs/stage2_training/v7_epoch8_clean_seed21/tree_enhanced_clean,"
    "outputs/stage2_training/v7_epoch8_clean_seed42/tree_enhanced_clean"
)
DEFAULT_STAGE1_CHECKPOINT = Path(
    "outputs/stage1_training/"
    "minimal_tree_v3_gpt5mini_role_only_lse_mil_pu_v7_uniform_trainpool_cached_connector_"
    "max_lr3e-5_reg1e-2/checkpoints/checkpoint_epoch_0008.pt"
)
SELECTION_METRICS = (
    "macro_f1_at_2",
    "macro_f1_at_5",
    "macro_f1_at_10",
    "macro_f1_dedup",
    "micro_f1_dedup",
)


def parse_csv_paths(text: str) -> tuple[Path, ...]:
    paths = tuple(Path(item.strip()) for item in text.split(",") if item.strip())
    if not paths:
        raise argparse.ArgumentTypeError("model-dir list is empty")
    return paths


def parse_thresholds(text: str) -> tuple[float, ...]:
    values = tuple(sorted({float(item.strip()) for item in text.split(",") if item.strip()}))
    if not values or any(value < 0.0 or value > 1.0 for value in values):
        raise argparse.ArgumentTypeError("thresholds must lie in [0,1]")
    return values


def parse_args() -> argparse.Namespace:
    defaults = canonical_dev_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_DEV / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument(
        "--role-ids-tsv",
        default=str(GPT5_MINI_MIN_TREE_DEV / "role_description_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--role-embeddings",
        default=str(GPT5_MINI_MIN_TREE_DEV / "role_description_embeddings.npy"),
    )
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument(
        "--history-paper-fos-weights-tsv",
        default=str(defaults.history_paper_fos_weights_tsv),
    )
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--model-dirs", type=parse_csv_paths, default=parse_csv_paths(DEFAULT_MODEL_DIRS))
    parser.add_argument("--stage1-checkpoint", default=str(DEFAULT_STAGE1_CHECKPOINT))
    parser.add_argument(
        "--score-space",
        choices=("projected_cosine", "raw_cosine"),
        default="projected_cosine",
    )
    parser.add_argument(
        "--expert-profile-mode",
        choices=("node_conditioned", "global"),
        default="node_conditioned",
    )
    parser.add_argument(
        "--threshold-grid",
        type=parse_thresholds,
        default=parse_thresholds(",".join(f"{value / 100:.2f}" for value in range(5, 96))),
    )
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument("--selection-metric", choices=SELECTION_METRICS, default="macro_f1_at_5")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--out-dir",
        default="outputs/stage2_training/v7_epoch8_tree_clean_dev2018_threshold_tuning_seeds13_21_42",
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


def model_label(model_dir: Path) -> str:
    parent = model_dir.parent.name
    if parent == "stage2_training":
        return model_dir.name
    return parent if parent else model_dir.name


def load_model_edge_scores(
    model_dir: Path,
    paths: Stage1Paths,
    *,
    batch_size: int,
    device: str,
) -> dict[str, dict[tuple[str, str], float]]:
    config_path = model_dir / "run_config.json"
    checkpoint = model_dir / "best_model.pt"
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    train_config = run_config["config"]
    rows = predict_stage2_cut_edges(
        role_descriptions_jsonl=paths.role_descriptions_jsonl,
        role_ids_tsv=paths.role_ids_tsv,
        role_embeddings_npy=paths.role_embeddings_npy,
        checkpoint_path=checkpoint,
        model_type=str(train_config["model_type"]),
        hidden_dim=int(train_config["hidden_dim"]),
        tree_passes=int(train_config.get("tree_passes", 1)),
        dropout=float(train_config["dropout"]),
        batch_size=batch_size,
        device_name=device,
        threshold=0.5,
    )
    scores: dict[str, dict[tuple[str, str], float]] = {}
    for row in rows:
        scores.setdefault(str(row["paper_id"]), {})[
            (str(row["parent_node_id"]), str(row["child_node_id"]))
        ] = float(row["pred_score"])
    return scores


def task_metrics(
    *,
    task,
    model: str,
    threshold: float,
    selected: Sequence[tuple[int, str, float]],
    region_count: int,
    candidate_pool_size: int,
) -> dict[str, object]:
    gold = set(task.author_ids)
    ranked = rank_assigned_owners(list(selected))
    pred = {expert_id for expert_id, _, _ in ranked}
    hits = len(pred & gold)
    precision = safe_div(hits, len(pred))
    recall = safe_div(hits, len(gold))
    row: dict[str, object] = {
        "model": model,
        "paper_id": task.paper_id,
        "threshold": threshold,
        "gold_team_size": len(gold),
        "pred_region_count": region_count,
        "pred_size_dedup": len(pred),
        "hits_dedup": hits,
        "precision_dedup": precision,
        "recall_dedup": recall,
        "f1_dedup": safe_div(2.0 * precision * recall, precision + recall),
        "candidate_pool_size": candidate_pool_size,
        "pred_author_ids": ",".join(expert_id for expert_id, _, _ in ranked),
        "gold_author_ids": ",".join(task.author_ids),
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


def summarize(model: str, threshold: float, rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    hits = sum(int(row["hits_dedup"]) for row in rows)
    pred = sum(int(row["pred_size_dedup"]) for row in rows)
    gold = sum(int(row["gold_team_size"]) for row in rows)
    micro_p = safe_div(hits, pred)
    micro_r = safe_div(hits, gold)
    result: dict[str, object] = {
        "model": model,
        "threshold": threshold,
        "papers": len(rows),
        "macro_precision_dedup": float(np.mean([float(row["precision_dedup"]) for row in rows])),
        "macro_recall_dedup": float(np.mean([float(row["recall_dedup"]) for row in rows])),
        "macro_f1_dedup": float(np.mean([float(row["f1_dedup"]) for row in rows])),
        "micro_precision_dedup": micro_p,
        "micro_recall_dedup": micro_r,
        "micro_f1_dedup": safe_div(2.0 * micro_p * micro_r, micro_p + micro_r),
        "avg_pred_region_count": float(np.mean([int(row["pred_region_count"]) for row in rows])),
        "avg_gold_team_size": float(np.mean([int(row["gold_team_size"]) for row in rows])),
        "total_hits_dedup": hits,
        "total_pred_dedup": pred,
        "total_gold": gold,
    }
    for k in (2, 5, 10):
        result[f"macro_precision_at_{k}"] = float(
            np.mean([float(row[f"precision_at_{k}"]) for row in rows])
        )
        result[f"macro_recall_at_{k}"] = float(
            np.mean([float(row[f"recall_at_{k}"]) for row in rows])
        )
        result[f"macro_f1_at_{k}"] = float(np.mean([float(row[f"f1_at_{k}"]) for row in rows]))
        result[f"papers_with_fewer_than_{k}_predictions"] = sum(
            int(row["pred_size_dedup"]) < k for row in rows
        )
    return result


def mean_summaries(
    thresholds: Sequence[float],
    summaries: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    metric_names = (
        "macro_precision_dedup",
        "macro_recall_dedup",
        "macro_f1_dedup",
        "micro_precision_dedup",
        "micro_recall_dedup",
        "micro_f1_dedup",
        "avg_pred_region_count",
        "avg_gold_team_size",
        *(f"macro_{metric}_at_{k}" for k in (2, 5, 10) for metric in ("precision", "recall", "f1")),
        *(f"papers_with_fewer_than_{k}_predictions" for k in (2, 5, 10)),
    )
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        matching = [row for row in summaries if float(row["threshold"]) == threshold]
        rows.append(
            {
                "threshold": threshold,
                "models": len(matching),
                **{
                    metric: float(np.mean([float(row[metric]) for row in matching]))
                    for metric in metric_names
                },
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if args.candidate_top_m < 1:
        raise SystemExit("--candidate-top-m must be positive")
    paths = paths_from_args(args)
    stage1_checkpoint = Path(args.stage1_checkpoint)
    required = [
        *asdict(paths).values(),
        Path(args.taxonomy_edges),
        *((model_dir / "run_config.json") for model_dir in args.model_dirs),
        *((model_dir / "best_model.pt") for model_dir in args.model_dirs),
    ]
    if args.score_space == "projected_cosine":
        required.append(stage1_checkpoint)
    missing = [str(path) for path in required if path and not Path(path).exists()]
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    edge_scores_by_model = {
        model_label(model_dir): load_model_edge_scores(
            model_dir,
            paths,
            batch_size=args.batch_size,
            device=args.device,
        )
        for model_dir in args.model_dirs
    }

    device = choose_device(args.device)
    if args.score_space == "projected_cosine":
        dataset = Stage1Dataset(
            paths,
            max_papers=args.max_papers,
            node_link_mode="minimal_tree",
            node_weight_mode="max_weighted",
            expert_profile_mode=args.expert_profile_mode,
            taxonomy_edges=Path(args.taxonomy_edges),
        )
        stage1_model = load_stage1_model(
            stage1_checkpoint,
            dataset.input_dim,
            device,
        )
        checkpoint_config = torch.load(
            stage1_checkpoint,
            map_location="cpu",
            weights_only=False,
        ).get("config") or {}
        trained_profile_mode = str(
            checkpoint_config.get("expert_profile_mode") or "node_conditioned"
        )
        if trained_profile_mode != args.expert_profile_mode:
            raise ValueError(
                f"{stage1_checkpoint} was trained with "
                f"expert_profile_mode={trained_profile_mode}, expected "
                f"{args.expert_profile_mode}"
            )
        assigner = ProjectedTaxonomyAssigner(
            TrainedTopMUnionEvaluator(dataset, stage1_model, device)
        )
    else:
        name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
        tasks = load_tasks(
            paths.sample_jsonl,
            paths.role_descriptions_jsonl,
            name_to_fos_id,
            max_papers=args.max_papers,
        )
        candidate_author_ids = sorted(
            {author_id for task in tasks for author_id in task.author_ids}
        )
        assigner = UntrainedTaxonomyAssigner(
            paths=paths,
            tasks=tasks,
            link_mode="minimal_tree",
            node_weight_mode="max_weighted",
            ancestor_resolver=MinimalTreeResolver(
                load_child_to_parents(Path(args.taxonomy_edges))
            ),
            include_root_node=False,
            root_queries=None,
            candidate_author_ids=candidate_author_ids,
            expert_profile_mode=args.expert_profile_mode,
        )
        dataset = type("RawDatasetView", (), {"tasks": tasks})()
    role_rows_by_paper: dict[str, list[dict]] = {}
    with paths.role_descriptions_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            role_rows_by_paper.setdefault(str(row["paper_id"]), []).append(row)

    per_task: dict[tuple[str, float], list[dict[str, object]]] = {
        (model, threshold): []
        for model in edge_scores_by_model
        for threshold in args.threshold_grid
    }
    for task_idx, task in enumerate(dataset.tasks, start=1):
        nodes, edges, _ = tree_nodes_and_edges(task, role_rows_by_paper.get(task.paper_id, []))
        rankings, _ = node_rankings(task, assigner, args.candidate_top_m)
        candidate_pool = sorted({expert_id for ranking in rankings.values() for expert_id, _ in ranking})
        for model, scores_by_paper in edge_scores_by_model.items():
            probabilities = scores_by_paper.get(task.paper_id, {})
            partition_cache: dict[
                frozenset[tuple[str, str]],
                tuple[list[list[str]], list[tuple[int, str, float]]],
            ] = {}
            for threshold in args.threshold_grid:
                cuts = frozenset(edge for edge in edges if probabilities.get(edge, 0.0) >= threshold)
                cached = partition_cache.get(cuts)
                if cached is None:
                    regions = connected_components(nodes, edges, set(cuts))
                    _, selected = assignment_objective(regions, rankings, candidate_pool)
                    cached = (regions, selected)
                    partition_cache[cuts] = cached
                regions, selected = cached
                per_task[(model, threshold)].append(
                    task_metrics(
                        task=task,
                        model=model,
                        threshold=threshold,
                        selected=selected,
                        region_count=len(regions),
                        candidate_pool_size=len(candidate_pool),
                    )
                )
        if args.progress_every > 0 and (
            task_idx % args.progress_every == 0 or task_idx == len(dataset.tasks)
        ):
            print(f"threshold_tune_progress tasks={task_idx}/{len(dataset.tasks)}", flush=True)

    summaries = [
        summarize(model, threshold, per_task[(model, threshold)])
        for model in edge_scores_by_model
        for threshold in args.threshold_grid
    ]
    mean_rows = mean_summaries(args.threshold_grid, summaries)
    best_row = max(
        mean_rows,
        key=lambda row: (
            float(row[args.selection_metric]),
            float(row["macro_f1_dedup"]),
            -abs(float(row["avg_pred_region_count"]) - float(row["avg_gold_team_size"])),
            -abs(float(row["threshold"]) - 0.5),
        ),
    )
    best_threshold = float(best_row["threshold"])
    write_tsv(out_dir / "threshold_grid_metrics_by_model.tsv", summaries)
    write_tsv(out_dir / "threshold_grid_metrics_mean.tsv", mean_rows)
    write_tsv(
        out_dir / "best_threshold_per_task.tsv",
        [
            row
            for model in edge_scores_by_model
            for row in per_task[(model, best_threshold)]
        ],
    )
    best_summary = {
        "selection_split": "external_2018_dev_500",
        "selection_scope": (
            "one global threshold selected on the external dev curve for one trained model"
            if len(edge_scores_by_model) == 1
            else "one shared threshold selected by the mean external dev curve across models"
        ),
        "selection_metric": args.selection_metric,
        "best_threshold": best_threshold,
        "best_mean_metrics": best_row,
        "models": list(edge_scores_by_model),
    }
    (out_dir / "best_threshold.json").write_text(
        json.dumps(best_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "paths": {key: str(value) for key, value in asdict(paths).items()},
                "model_dirs": [str(path) for path in args.model_dirs],
                "stage1_checkpoint": (
                    str(stage1_checkpoint)
                    if args.score_space == "projected_cosine"
                    else ""
                ),
                "score_space": args.score_space,
                "expert_profile_mode": args.expert_profile_mode,
                "taxonomy_edges": args.taxonomy_edges,
                "threshold_grid": list(args.threshold_grid),
                "candidate_top_m": args.candidate_top_m,
                "selection_metric": args.selection_metric,
                "node_weight_mode": "max_weighted",
                "assignment": (
                    f"{args.score_space} Top-M union and Hungarian unique-owner matching"
                ),
                "fixed_k_precision_denominator": "K even when fewer than K owners are predicted",
                "test_split_used_for_selection": False,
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
