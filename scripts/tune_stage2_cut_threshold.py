#!/usr/bin/env python3
"""Tune the Stage-2 edge threshold on the paper-held-out internal dev split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_taxaresp_gain_dist_cut_official import (  # noqa: E402
    assignment_objective,
    connected_components,
    load_role_rows_by_paper,
    node_rankings,
    tree_nodes_and_edges,
)
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_train_paths  # noqa: E402
from src.stage1_smoke_training import Stage1Paths, load_fos_name_to_id, load_tasks  # noqa: E402


GPT5_MINI_MIN_TREE_TRAIN = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini"
)
DEFAULT_MODEL_DIR = Path("outputs/stage2_training/tree_passing_train5000_gpt5mini_untrained_v1")


def parse_thresholds(text: str) -> list[float]:
    values: list[float] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not 0.0 <= value <= 1.0:
            raise argparse.ArgumentTypeError(f"threshold outside [0,1]: {value}")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("threshold grid is empty")
    return sorted(set(values))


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
    parser.add_argument("--prediction-tsv", default=str(DEFAULT_MODEL_DIR / "dev_predictions.tsv"))
    parser.add_argument(
        "--threshold-grid",
        default=",".join(f"{value / 100:.2f}" for value in range(30, 81)),
        help="Comma-separated edge probability thresholds; default is 0.30 through 0.80 by 0.01.",
    )
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument("--selection-metric", choices=("macro_f1_at_2", "macro_f1_at_5", "macro_f1_at_10"), default="macro_f1_at_5")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--out-dir",
        default="outputs/stage2_training/tree_passing_train5000_gpt5mini_untrained_v1_dev_threshold_tuning_topm20_sum",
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


def load_edge_scores(path: Path) -> tuple[dict[str, dict[tuple[str, str], float]], set[str]]:
    by_paper: dict[str, dict[tuple[str, str], float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            paper_id = str(row["paper_id"])
            by_paper.setdefault(paper_id, {})[
                (str(row["parent_node_id"]), str(row["child_node_id"]))
            ] = float(row["pred_score"])
    return by_paper, set(by_paper)


def task_metrics(
    *,
    paper_id: str,
    gold_ids: Sequence[str],
    selected: Sequence[tuple[int, str, float]],
    threshold: float,
    region_count: int,
    candidate_pool_size: int,
) -> dict[str, object]:
    gold = set(gold_ids)
    ranked = [
        expert_id
        for _, expert_id, _ in sorted(
            selected,
            key=lambda item: (-float(item[2]), int(item[0]), str(item[1])),
        )
    ]
    row: dict[str, object] = {
        "paper_id": paper_id,
        "threshold": threshold,
        "gold_team_size": len(gold),
        "pred_region_count": region_count,
        "assigned_region_count": len(selected),
        "incomplete_region_count": region_count - len(selected),
        "candidate_pool_size": candidate_pool_size,
        "ranked_author_ids": ",".join(ranked),
    }
    for k in (2, 5, 10):
        hits = len(set(ranked[:k]) & gold)
        precision = safe_div(hits, k)
        recall = safe_div(hits, len(gold))
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        row[f"hits_at_{k}"] = hits
        row[f"precision_at_{k}"] = precision
        row[f"recall_at_{k}"] = recall
        row[f"f1_at_{k}"] = f1
    return row


def summarize(
    threshold: float,
    rows: Sequence[Mapping[str, object]],
    candidate_authors: int,
) -> dict[str, object]:
    result: dict[str, object] = {
        "threshold": threshold,
        "papers": len(rows),
        "candidate_authors": candidate_authors,
        "incomplete_papers": sum(int(row["incomplete_region_count"]) > 0 for row in rows),
        "incomplete_regions": sum(int(row["incomplete_region_count"]) for row in rows),
        "avg_pred_region_count": float(np.mean([int(row["pred_region_count"]) for row in rows])),
        "avg_assigned_region_count": float(np.mean([int(row["assigned_region_count"]) for row in rows])),
        "avg_gold_team_size": float(np.mean([int(row["gold_team_size"]) for row in rows])),
    }
    total_gold = sum(int(row["gold_team_size"]) for row in rows)
    for k in (2, 5, 10):
        hits = sum(int(row[f"hits_at_{k}"]) for row in rows)
        macro_p = float(np.mean([float(row[f"precision_at_{k}"]) for row in rows]))
        macro_r = float(np.mean([float(row[f"recall_at_{k}"]) for row in rows]))
        macro_f1 = float(np.mean([float(row[f"f1_at_{k}"]) for row in rows]))
        micro_p = safe_div(hits, len(rows) * k)
        micro_r = safe_div(hits, total_gold)
        micro_f1 = safe_div(2.0 * micro_p * micro_r, micro_p + micro_r)
        result.update(
            {
                f"macro_precision_at_{k}": macro_p,
                f"macro_recall_at_{k}": macro_r,
                f"macro_f1_at_{k}": macro_f1,
                f"micro_precision_at_{k}": micro_p,
                f"micro_recall_at_{k}": micro_r,
                f"micro_f1_at_{k}": micro_f1,
                f"hits_at_{k}": hits,
                f"papers_with_fewer_than_{k}_predictions": sum(
                    int(row["assigned_region_count"]) < k for row in rows
                ),
            }
        )
    return result


def main() -> None:
    args = parse_args()
    thresholds = parse_thresholds(args.threshold_grid)
    paths = paths_from_args(args)
    prediction_path = Path(args.prediction_tsv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [str(path) for path in asdict(paths).values() if path and not Path(path).exists()]
    missing.extend(
        str(path)
        for path in (prediction_path, Path(args.taxonomy_edges))
        if not path.exists()
    )
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    edge_scores_by_paper, dev_paper_ids = load_edge_scores(prediction_path)
    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    all_tasks = load_tasks(paths.sample_jsonl, paths.role_descriptions_jsonl, name_to_fos_id)
    dev_tasks = [task for task in all_tasks if task.paper_id in dev_paper_ids]
    if len(dev_tasks) != len(dev_paper_ids):
        raise ValueError(
            f"dev predictions contain {len(dev_paper_ids)} papers but only {len(dev_tasks)} tasks were loaded"
        )
    role_rows_by_paper = load_role_rows_by_paper(paths.role_descriptions_jsonl)
    resolver = MinimalTreeResolver(load_child_to_parents(Path(args.taxonomy_edges)))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=all_tasks,
        link_mode="minimal_tree",
        node_weight_mode="unweighted",
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
    )

    per_task_by_threshold: dict[float, list[dict[str, object]]] = {
        threshold: [] for threshold in thresholds
    }
    for task_idx, task in enumerate(dev_tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, _ = tree_nodes_and_edges(task, role_rows)
        paper_scores = edge_scores_by_paper[task.paper_id]
        rankings, _ = node_rankings(task, assigner, args.candidate_top_m)
        candidate_pool = sorted(
            {expert_id for ranking in rankings.values() for expert_id, _ in ranking}
        )
        for threshold in thresholds:
            cut_pairs = {
                edge for edge in edges if paper_scores.get(edge, 0.0) >= threshold
            }
            regions = connected_components(nodes, edges, cut_pairs)
            _, selected = assignment_objective(regions, rankings, candidate_pool)
            per_task_by_threshold[threshold].append(
                task_metrics(
                    paper_id=task.paper_id,
                    gold_ids=task.author_ids,
                    selected=selected,
                    threshold=threshold,
                    region_count=len(regions),
                    candidate_pool_size=len(candidate_pool),
                )
            )
        if args.progress_every > 0 and (
            task_idx % args.progress_every == 0 or task_idx == len(dev_tasks)
        ):
            print(f"tune_progress tasks={task_idx}/{len(dev_tasks)}", flush=True)

    summary_rows = [
        summarize(threshold, per_task_by_threshold[threshold], len(assigner.author_ids))
        for threshold in thresholds
    ]
    best_row = max(
        summary_rows,
        key=lambda row: (
            float(row[args.selection_metric]),
            float(row["macro_f1_at_2"]),
            float(row["macro_f1_at_10"]),
            -abs(float(row["threshold"]) - 0.5),
        ),
    )
    best_threshold = float(best_row["threshold"])
    write_tsv(out_dir / "threshold_grid_metrics.tsv", summary_rows)
    write_tsv(
        out_dir / "best_threshold_per_task.tsv",
        per_task_by_threshold[best_threshold],
    )
    best_summary = {
        "selection_split": "stage2_train_internal_dev",
        "selection_metric": args.selection_metric,
        "best_threshold": best_threshold,
        "best_metrics": best_row,
    }
    (out_dir / "best_threshold.json").write_text(
        json.dumps(best_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "paths": {key: str(value) for key, value in asdict(paths).items()},
                "prediction_tsv": str(prediction_path),
                "taxonomy_edges": args.taxonomy_edges,
                "thresholds": thresholds,
                "candidate_top_m": args.candidate_top_m,
                "selection_metric": args.selection_metric,
                "candidate_pool": "all train_5000 gold authors; dev papers are the classifier paper-held-out split",
                "ranking": "Hungarian-assigned unique region owners sorted by descending region score",
                "precision_denominator": "fixed K",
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
