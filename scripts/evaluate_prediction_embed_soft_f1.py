#!/usr/bin/env python3
"""Evaluate JSONL team predictions with dataset-specific embedding-soft F1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embed_soft_f1 import (  # noqa: E402
    build_expert_mean_embeddings,
    dedupe,
    evaluate_task,
    load_gold_teams,
    summarize_task_metrics,
)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    threshold: float
    tasks_jsonl: Path
    author_papers_tsv: Path
    history_ids_tsv: Path
    history_embeddings_npy: Path


@dataclass(frozen=True)
class PredictionVariant:
    method: str
    variant: str
    predictions: dict[str, list[str]]
    source_task_ids: set[str]
    source_status: dict[str, str]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction-dir", required=True)
    p.add_argument(
        "--additional-prediction-file",
        action="append",
        default=[],
        help="Additional JSONL prediction file; may be repeated.",
    )
    p.add_argument("--out-dir", default="outputs/embed_soft_f1_prediction_files")
    p.add_argument("--dblp-threshold", type=float, default=0.3065)
    p.add_argument("--uspto-threshold", type=float, default=0.2989)
    p.add_argument("--rank-cutoffs", default="2,5,10")
    p.add_argument(
        "--dblp-tasks-jsonl",
        default=(
            "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
            "highconf2_histge5/test_500.jsonl"
        ),
    )
    p.add_argument(
        "--dblp-author-papers-tsv",
        default=(
            "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
            "highconf2_histge5/test_history_embedding_inputs/author_history_papers.tsv"
        ),
    )
    p.add_argument(
        "--dblp-history-ids-tsv",
        default=(
            "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
            "highconf2_histge5/test_history_embeddings_openai/"
            "history_paper_embedding_ids.tsv"
        ),
    )
    p.add_argument(
        "--dblp-history-embeddings",
        default=(
            "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
            "highconf2_histge5/test_history_embeddings_openai/"
            "history_paper_embeddings.npy"
        ),
    )
    p.add_argument(
        "--uspto-tasks-jsonl",
        default="outputs/uspto_teamformationdata_test_2019/test_500.jsonl",
    )
    p.add_argument(
        "--uspto-author-papers-tsv",
        default=(
            "outputs/uspto_teamformationdata_test_2019/expert_history_inputs/"
            "author_history_papers.tsv"
        ),
    )
    p.add_argument(
        "--uspto-history-ids-tsv",
        default=(
            "outputs/uspto_teamformationdata_test_2019/expert_history_inputs/"
            "history_paper_embedding_ids.tsv"
        ),
    )
    p.add_argument(
        "--uspto-history-embeddings",
        default=(
            "outputs/uspto_teamformationdata_test_2019/expert_history_inputs/"
            "history_paper_embeddings.npy"
        ),
    )
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def row_paper_id(row: dict[str, Any]) -> str:
    return str(row.get("paper_id") or row.get("id") or "")


def row_ground_truth(row: dict[str, Any]) -> list[str]:
    for field in (
        "true_team",
        "ground_truth_author_ids",
        "gt_author_ids",
        "ground_truth",
    ):
        if isinstance(row.get(field), list):
            return dedupe(row[field])
    return []


def infer_dataset(
    rows: list[dict[str, Any]],
    paper_ids_by_dataset: dict[str, set[str]],
    path: Path,
) -> str:
    source_ids = {row_paper_id(row) for row in rows if row_paper_id(row)}
    overlaps = {
        dataset: len(source_ids & paper_ids)
        for dataset, paper_ids in paper_ids_by_dataset.items()
    }
    dataset = max(overlaps, key=overlaps.get)
    if overlaps[dataset] == 0:
        raise ValueError(f"Cannot map {path} to a configured dataset: overlaps={overlaps}")
    tied = [name for name, overlap in overlaps.items() if overlap == overlaps[dataset]]
    if len(tied) > 1:
        raise ValueError(f"Ambiguous dataset for {path}: overlaps={overlaps}")
    return dataset


def method_name(path: Path) -> str:
    name = path.stem.removesuffix("-predictions")
    if name.endswith("-1") or name.endswith("-2"):
        name = name[:-2]
    return name


def build_ranked_variants(
    rows: list[dict[str, Any]],
    method: str,
    gold_teams: dict[str, list[str]],
    cutoffs: list[int],
) -> list[PredictionVariant]:
    ranked: dict[str, list[str]] = {}
    status: dict[str, str] = {}
    for row in rows:
        paper_id = row_paper_id(row)
        if not paper_id:
            continue
        if paper_id in ranked:
            raise ValueError(f"Duplicate ranked prediction for {method}: {paper_id}")
        ranked[paper_id] = dedupe(row.get("predicted_author_ids") or [])
        status[paper_id] = "present"

    variants: list[PredictionVariant] = []
    source_ids = set(ranked)
    team_size_predictions = {
        paper_id: ranking[: len(gold_teams.get(paper_id, []))]
        for paper_id, ranking in ranked.items()
    }
    variants.append(
        PredictionVariant(
            method=method,
            variant="oracle_top_gold_team_size_diagnostic",
            predictions=team_size_predictions,
            source_task_ids=source_ids,
            source_status=status,
        )
    )
    for cutoff in cutoffs:
        variants.append(
            PredictionVariant(
                method=method,
                variant=f"top{cutoff}",
                predictions={
                    paper_id: ranking[:cutoff] for paper_id, ranking in ranked.items()
                },
                source_task_ids=source_ids,
                source_status=status,
            )
        )
    variants.append(
        PredictionVariant(
            method=method,
            variant="full_stored_ranking",
            predictions=ranked,
            source_task_ids=source_ids,
            source_status=status,
        )
    )
    return variants


def build_natural_variant(
    rows: list[dict[str, Any]],
    method: str,
) -> list[PredictionVariant]:
    predictions: dict[str, list[str]] = {}
    status: dict[str, str] = {}
    for row in rows:
        paper_id = row_paper_id(row)
        if not paper_id:
            continue
        if paper_id in predictions:
            raise ValueError(f"Duplicate natural prediction for {method}: {paper_id}")
        predictions[paper_id] = dedupe(row.get("predictions") or [])
        status[paper_id] = "present"
    return [
        PredictionVariant(
            method=method,
            variant="natural_team",
            predictions=predictions,
            source_task_ids=set(predictions),
            source_status=status,
        )
    ]


def build_kdd09_variants(
    rows: list[dict[str, Any]],
    method: str,
) -> list[PredictionVariant]:
    settings = sorted({str(row.get("graph_setting") or "unknown") for row in rows})
    fields = (
        ("full_team", "full_team_ids"),
        ("functional_providers", "functional_provider_ids"),
        ("assigned_providers", "assigned_provider_ids"),
    )
    variants: list[PredictionVariant] = []
    for setting in settings:
        setting_rows: dict[str, dict[str, Any]] = {}
        for row in rows:
            if str(row.get("graph_setting") or "unknown") != setting:
                continue
            paper_id = row_paper_id(row)
            if not paper_id:
                continue
            if paper_id in setting_rows:
                raise ValueError(f"Duplicate KDD09 row for {setting}/{paper_id}")
            setting_rows[paper_id] = row
        for variant_label, field in fields:
            predictions = {
                paper_id: dedupe(row.get(field) or [])
                if str(row.get("status") or "") == "success"
                else []
                for paper_id, row in setting_rows.items()
            }
            variants.append(
                PredictionVariant(
                    method=method,
                    variant=f"{setting}:{variant_label}",
                    predictions=predictions,
                    source_task_ids=set(setting_rows),
                    source_status={
                        paper_id: str(row.get("status") or "")
                        for paper_id, row in setting_rows.items()
                    },
                )
            )
    return variants


def build_variants(
    rows: list[dict[str, Any]],
    path: Path,
    gold_teams: dict[str, list[str]],
    cutoffs: list[int],
) -> list[PredictionVariant]:
    method = method_name(path)
    if any(isinstance(row.get("predictions"), list) for row in rows):
        return build_natural_variant(rows, method)
    if any(isinstance(row.get("full_team_ids"), list) for row in rows):
        return build_kdd09_variants(rows, method)
    if any(isinstance(row.get("predicted_author_ids"), list) for row in rows):
        return build_ranked_variants(rows, method, gold_teams, cutoffs)
    raise ValueError(f"No supported prediction field in {path}")


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty TSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    out_dir = Path(args.out_dir)
    cutoffs = sorted({int(value) for value in args.rank_cutoffs.split(",") if value.strip()})

    configs = {
        "DBLP": DatasetConfig(
            name="DBLP",
            threshold=args.dblp_threshold,
            tasks_jsonl=Path(args.dblp_tasks_jsonl),
            author_papers_tsv=Path(args.dblp_author_papers_tsv),
            history_ids_tsv=Path(args.dblp_history_ids_tsv),
            history_embeddings_npy=Path(args.dblp_history_embeddings),
        ),
        "USPTO": DatasetConfig(
            name="USPTO",
            threshold=args.uspto_threshold,
            tasks_jsonl=Path(args.uspto_tasks_jsonl),
            author_papers_tsv=Path(args.uspto_author_papers_tsv),
            history_ids_tsv=Path(args.uspto_history_ids_tsv),
            history_embeddings_npy=Path(args.uspto_history_embeddings),
        ),
    }
    paper_orders: dict[str, list[str]] = {}
    gold_teams_by_dataset: dict[str, dict[str, list[str]]] = {}
    for name, config in configs.items():
        order, teams = load_gold_teams(config.tasks_jsonl)
        paper_orders[name] = order
        gold_teams_by_dataset[name] = teams

    input_files = sorted(
        {
            *prediction_dir.glob("*.jsonl"),
            *(Path(path) for path in args.additional_prediction_file),
        },
        key=str,
    )
    if not input_files:
        raise SystemExit(f"No JSONL prediction files found in {prediction_dir}")
    loaded_files = {path: load_jsonl(path) for path in input_files}
    paper_ids_by_dataset = {
        name: set(teams) for name, teams in gold_teams_by_dataset.items()
    }
    dataset_by_file = {
        path: infer_dataset(rows, paper_ids_by_dataset, path)
        for path, rows in loaded_files.items()
    }

    needed_experts_by_dataset: dict[str, set[str]] = defaultdict(set)
    for dataset, teams in gold_teams_by_dataset.items():
        for gold in teams.values():
            needed_experts_by_dataset[dataset].update(gold)
    for path, rows in loaded_files.items():
        dataset = dataset_by_file[path]
        for row in rows:
            for field in (
                "predictions",
                "predicted_author_ids",
                "full_team_ids",
                "functional_provider_ids",
                "assigned_provider_ids",
            ):
                if isinstance(row.get(field), list):
                    needed_experts_by_dataset[dataset].update(str(x) for x in row[field])

    expert_vectors_by_dataset: dict[str, dict[str, Any]] = {}
    embedding_audits: dict[str, dict[str, int]] = {}
    for dataset, config in configs.items():
        vectors, audit = build_expert_mean_embeddings(
            config.author_papers_tsv,
            config.history_ids_tsv,
            config.history_embeddings_npy,
            needed_experts_by_dataset[dataset],
        )
        expert_vectors_by_dataset[dataset] = vectors
        embedding_audits[dataset] = audit

    summary_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    file_audits: list[dict[str, Any]] = []
    for path, rows in loaded_files.items():
        dataset = dataset_by_file[path]
        config = configs[dataset]
        paper_order = paper_orders[dataset]
        gold_teams = gold_teams_by_dataset[dataset]
        source_ids = {row_paper_id(row) for row in rows if row_paper_id(row)}
        unknown_source_tasks = sorted(source_ids - set(gold_teams))
        ground_truth_mismatches = 0
        for row in rows:
            paper_id = row_paper_id(row)
            source_gold = row_ground_truth(row)
            if paper_id in gold_teams and source_gold:
                if set(source_gold) != set(gold_teams[paper_id]):
                    ground_truth_mismatches += 1
        variants = build_variants(rows, path, gold_teams, cutoffs)
        file_audits.append(
            {
                "prediction_file": str(path),
                "dataset": dataset,
                "source_rows": len(rows),
                "source_unique_tasks": len(source_ids),
                "canonical_tasks": len(gold_teams),
                "missing_canonical_tasks": len(set(gold_teams) - source_ids),
                "unknown_source_tasks": len(unknown_source_tasks),
                "ground_truth_mismatches": ground_truth_mismatches,
                "variants": len(variants),
            }
        )

        for variant in variants:
            variant_task_rows: list[dict[str, Any]] = []
            for paper_id in paper_order:
                predictions = variant.predictions.get(paper_id, [])
                metrics = evaluate_task(
                    predictions,
                    gold_teams[paper_id],
                    expert_vectors_by_dataset[dataset],
                    config.threshold,
                )
                row = {
                    "dataset": dataset,
                    "prediction_file": path.name,
                    "method": variant.method,
                    "variant": variant.variant,
                    "cosine_distance_threshold": config.threshold,
                    "paper_id": paper_id,
                    "source_row_present": int(paper_id in variant.source_task_ids),
                    "source_status": variant.source_status.get(
                        paper_id, "missing_source_row"
                    ),
                    **metrics,
                }
                variant_task_rows.append(row)
                task_rows.append(row)

            summary = summarize_task_metrics(variant_task_rows)
            summary_rows.append(
                {
                    "dataset": dataset,
                    "prediction_file": path.name,
                    "method": variant.method,
                    "variant": variant.variant,
                    "cosine_distance_threshold": config.threshold,
                    "source_tasks": len(variant.source_task_ids & set(gold_teams)),
                    "missing_source_tasks": len(set(gold_teams) - variant.source_task_ids),
                    **summary,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "metrics_summary.tsv", summary_rows)
    write_tsv(out_dir / "per_task_metrics.tsv", task_rows)
    write_tsv(out_dir / "prediction_file_audit.tsv", file_audits)
    primary_variant_names = {
        "natural_team",
        "full_stored_ranking",
        "large_weight:full_team",
        "strict_connected:full_team",
    }
    primary_rows = []
    for row in summary_rows:
        if row["variant"] not in primary_variant_names:
            continue
        primary_rows.append(
            {
                "dataset": row["dataset"],
                "prediction_file": row["prediction_file"],
                "method": row["method"],
                "variant": row["variant"],
                "cosine_distance_threshold": row["cosine_distance_threshold"],
                "benchmark_tasks": row["tasks"],
                "tasks_with_predictions": row["tasks_with_predictions"],
                "empty_prediction_tasks": row["empty_prediction_tasks"],
                "total_predictions": row["total_predictions"],
                "total_gold": row["total_gold"],
                "macro_embed_soft_precision_percent": (
                    100.0 * float(row["macro_embed_soft_precision"])
                ),
                "macro_embed_soft_recall_percent": (
                    100.0 * float(row["macro_embed_soft_recall"])
                ),
                "macro_embed_soft_f1_percent": (
                    100.0 * float(row["macro_embed_soft_f1"])
                ),
                "micro_embed_soft_precision_percent": (
                    100.0 * float(row["micro_embed_soft_precision"])
                ),
                "micro_embed_soft_recall_percent": (
                    100.0 * float(row["micro_embed_soft_recall"])
                ),
                "micro_embed_soft_f1_percent": (
                    100.0 * float(row["micro_embed_soft_f1"])
                ),
                "missing_prediction_vector_occurrences": row[
                    "missing_prediction_vector_occurrences"
                ],
                "missing_gold_vector_occurrences": row[
                    "missing_gold_vector_occurrences"
                ],
            }
        )
    write_tsv(out_dir / "primary_metrics.tsv", primary_rows)
    config_json = {
        "prediction_dir": str(prediction_dir),
        "additional_prediction_files": [
            str(Path(path)) for path in args.additional_prediction_file
        ],
        "out_dir": str(out_dir),
        "metric": (
            "Maximum-cardinality bipartite matching; exact IDs always match, "
            "otherwise expert mean-history cosine distance must be <= dataset threshold."
        ),
        "ranked_prediction_primary_variant": "full_stored_ranking",
        "ranked_prediction_team_size_policy": (
            "Use every expert stored in predicted_author_ids. The current "
            "CIKM22 and TOIS23 files each store 100 predicted experts per task."
        ),
        "rank_cutoffs": cutoffs,
        "datasets": {
            dataset: {
                "threshold": config.threshold,
                "tasks_jsonl": str(config.tasks_jsonl),
                "author_papers_tsv": str(config.author_papers_tsv),
                "history_ids_tsv": str(config.history_ids_tsv),
                "history_embeddings_npy": str(config.history_embeddings_npy),
                "embedding_audit": embedding_audits[dataset],
            }
            for dataset, config in configs.items()
        },
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"prediction_files={len(input_files)} summary_rows={len(summary_rows)}")
    print(f"metrics_summary={out_dir / 'metrics_summary.tsv'}")
    for row in summary_rows:
        if row["variant"] in primary_variant_names:
            print(
                f"{row['dataset']} {row['method']} {row['variant']} "
                f"macro_soft_f1={row['macro_embed_soft_f1']:.6f} "
                f"micro_soft_f1={row['micro_embed_soft_f1']:.6f}"
            )


if __name__ == "__main__":
    main()
