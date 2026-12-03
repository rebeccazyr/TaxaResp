#!/usr/bin/env python3
"""Evaluate JSONL team predictions with expert/inventor CiteGraph-soft F1."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_prediction_embed_soft_f1 import (  # noqa: E402
    build_variants,
    infer_dataset,
    load_jsonl,
    row_ground_truth,
    row_paper_id,
    write_tsv,
)
from src.citegraph_soft_f1 import (  # noqa: E402
    evaluate_task,
    load_membership,
    summarize_task_metrics,
)
from src.embed_soft_f1 import load_gold_teams  # noqa: E402


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    tasks_jsonl: Path
    membership_tsv: Path
    resolution: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction-dir", required=True)
    p.add_argument(
        "--additional-prediction-file",
        action="append",
        default=[],
        help="Additional JSONL prediction file; may be repeated.",
    )
    p.add_argument(
        "--out-dir",
        default="outputs/citegraph_soft_f1_prediction_files",
    )
    p.add_argument("--rank-cutoffs", default="2,5,10")
    p.add_argument(
        "--dblp-tasks-jsonl",
        default=(
            "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
            "highconf2_histge5/test_500.jsonl"
        ),
    )
    p.add_argument("--dblp-membership", required=True)
    p.add_argument("--dblp-resolution", required=True, type=float)
    p.add_argument(
        "--uspto-tasks-jsonl",
        default="outputs/uspto_teamformationdata_test_2019/test_500.jsonl",
    )
    p.add_argument("--uspto-membership", required=True)
    p.add_argument("--uspto-resolution", required=True, type=float)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    out_dir = Path(args.out_dir)
    cutoffs = sorted(
        {int(value) for value in args.rank_cutoffs.split(",") if value.strip()}
    )
    configs = {
        "DBLP": DatasetConfig(
            name="DBLP",
            tasks_jsonl=Path(args.dblp_tasks_jsonl),
            membership_tsv=Path(args.dblp_membership),
            resolution=args.dblp_resolution,
        ),
        "USPTO": DatasetConfig(
            name="USPTO",
            tasks_jsonl=Path(args.uspto_tasks_jsonl),
            membership_tsv=Path(args.uspto_membership),
            resolution=args.uspto_resolution,
        ),
    }

    paper_orders: dict[str, list[str]] = {}
    gold_teams_by_dataset: dict[str, dict[str, list[str]]] = {}
    memberships: dict[str, dict[str, str]] = {}
    for dataset, config in configs.items():
        order, teams = load_gold_teams(config.tasks_jsonl)
        paper_orders[dataset] = order
        gold_teams_by_dataset[dataset] = teams
        memberships[dataset] = load_membership(config.membership_tsv)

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
        dataset: set(teams)
        for dataset, teams in gold_teams_by_dataset.items()
    }
    dataset_by_file = {
        path: infer_dataset(rows, paper_ids_by_dataset, path)
        for path, rows in loaded_files.items()
    }

    summary_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    file_audits: list[dict[str, Any]] = []
    for path, rows in loaded_files.items():
        dataset = dataset_by_file[path]
        config = configs[dataset]
        paper_order = paper_orders[dataset]
        gold_teams = gold_teams_by_dataset[dataset]
        source_ids = {
            row_paper_id(row) for row in rows if row_paper_id(row)
        }
        unknown_source_tasks = sorted(source_ids - set(gold_teams))
        ground_truth_mismatches = 0
        for row in rows:
            paper_id = row_paper_id(row)
            source_gold = row_ground_truth(row)
            if (
                paper_id in gold_teams
                and source_gold
                and set(source_gold) != set(gold_teams[paper_id])
            ):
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
                metrics = evaluate_task(
                    variant.predictions.get(paper_id, []),
                    gold_teams[paper_id],
                    memberships[dataset],
                )
                row = {
                    "dataset": dataset,
                    "prediction_file": path.name,
                    "method": variant.method,
                    "variant": variant.variant,
                    "louvain_resolution": config.resolution,
                    "paper_id": paper_id,
                    "source_row_present": int(
                        paper_id in variant.source_task_ids
                    ),
                    "source_status": variant.source_status.get(
                        paper_id,
                        "missing_source_row",
                    ),
                    **metrics,
                }
                variant_task_rows.append(row)
                task_rows.append(row)
            summary_rows.append(
                {
                    "dataset": dataset,
                    "prediction_file": path.name,
                    "method": variant.method,
                    "variant": variant.variant,
                    "louvain_resolution": config.resolution,
                    "source_tasks": len(
                        variant.source_task_ids & set(gold_teams)
                    ),
                    "missing_source_tasks": len(
                        set(gold_teams) - variant.source_task_ids
                    ),
                    **summarize_task_metrics(variant_task_rows),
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
    primary_rows: list[dict[str, Any]] = []
    for row in summary_rows:
        if row["variant"] not in primary_variant_names:
            continue
        primary_rows.append(
            {
                "dataset": row["dataset"],
                "prediction_file": row["prediction_file"],
                "method": row["method"],
                "variant": row["variant"],
                "louvain_resolution": row["louvain_resolution"],
                "benchmark_tasks": row["tasks"],
                "tasks_with_predictions": row["tasks_with_predictions"],
                "empty_prediction_tasks": row["empty_prediction_tasks"],
                "total_predictions": row["total_predictions"],
                "total_gold": row["total_gold"],
                "macro_exact_f1_percent": (
                    100.0 * float(row["macro_exact_f1"])
                ),
                "macro_citegraph_soft_precision_percent": (
                    100.0 * float(row["macro_citegraph_soft_precision"])
                ),
                "macro_citegraph_soft_recall_percent": (
                    100.0 * float(row["macro_citegraph_soft_recall"])
                ),
                "macro_citegraph_soft_f1_percent": (
                    100.0 * float(row["macro_citegraph_soft_f1"])
                ),
                "micro_exact_f1_percent": (
                    100.0 * float(row["micro_exact_f1"])
                ),
                "micro_citegraph_soft_precision_percent": (
                    100.0 * float(row["micro_citegraph_soft_precision"])
                ),
                "micro_citegraph_soft_recall_percent": (
                    100.0 * float(row["micro_citegraph_soft_recall"])
                ),
                "micro_citegraph_soft_f1_percent": (
                    100.0 * float(row["micro_citegraph_soft_f1"])
                ),
                "missing_prediction_block_occurrences": row[
                    "missing_prediction_block_occurrences"
                ],
                "missing_gold_block_occurrences": row[
                    "missing_gold_block_occurrences"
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
            "otherwise prediction and gold expert must share one Louvain block."
        ),
        "ranked_prediction_primary_variant": "full_stored_ranking",
        "ranked_prediction_team_size_policy": (
            "Use every expert stored in predicted_author_ids, matching the "
            "Embedding Soft F1 evaluator. The gold-team-size truncation is "
            "reported only as oracle_top_gold_team_size_diagnostic."
        ),
        "rank_cutoffs": cutoffs,
        "datasets": {
            dataset: {
                "tasks_jsonl": str(config.tasks_jsonl),
                "membership_tsv": str(config.membership_tsv),
                "louvain_resolution": config.resolution,
                "membership_experts": len(memberships[dataset]),
                "membership_blocks": len(set(memberships[dataset].values())),
            }
            for dataset, config in configs.items()
        },
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"prediction_files={len(input_files)} summary_rows={len(summary_rows)}",
        flush=True,
    )
    print(f"metrics_summary={out_dir / 'metrics_summary.tsv'}", flush=True)
    for row in summary_rows:
        if row["variant"] in primary_variant_names:
            print(
                f"{row['dataset']} {row['method']} {row['variant']} "
                f"macro_soft_f1={row['macro_citegraph_soft_f1']:.6f} "
                f"micro_soft_f1={row['micro_citegraph_soft_f1']:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
