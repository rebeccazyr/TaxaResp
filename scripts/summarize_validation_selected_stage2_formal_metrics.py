#!/usr/bin/env python3
"""Combine fixed-K, native exact, Embed-Soft, and CiteGraph-Soft metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


VARIANTS = (
    "gpt5mini_multilingual_e5_epoch4",
    "gptoss20b_text_embedding3small_epoch7",
    "gptoss20b_multilingual_e5_epoch5",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=(
            "outputs/stage2_training/"
            "hierarchy_aware_boundary_validation_selected_stage1_seed13/"
            "dblp/formal_test_fixed_threshold_topm20"
        ),
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def one_row(path: Path) -> dict[str, str]:
    rows = read_tsv(path)
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def primary_soft_rows(
    path: Path,
    metric_column: str,
) -> dict[str, dict[str, str]]:
    rows = read_tsv(path)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("dataset") != "DBLP" or row.get("variant") != "natural_team":
            continue
        filename = str(row["prediction_file"])
        if not filename.endswith(".jsonl"):
            continue
        variant = Path(filename).stem
        if variant in VARIANTS:
            if variant in result:
                raise ValueError(f"duplicate soft-metric row for {variant} in {path}")
            float(row[metric_column])
            result[variant] = row
    missing = sorted(set(VARIANTS) - set(result))
    if missing:
        raise ValueError(f"missing variants in {path}: {missing}")
    return result


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    inference_manifest = json.loads(
        (root / "inference_manifest.json").read_text(encoding="utf-8")
    )
    run_by_variant = {
        str(run["variant"]): run for run in inference_manifest["runs"]
    }
    embed_rows = primary_soft_rows(
        root / "embed_soft_f1" / "primary_metrics.tsv",
        "macro_embed_soft_f1_percent",
    )
    cite_rows = primary_soft_rows(
        root / "citegraph_soft_f1" / "primary_metrics.tsv",
        "macro_citegraph_soft_f1_percent",
    )

    summary_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        native = one_row(root / variant / "metrics_summary.tsv")
        embed = embed_rows[variant]
        cite = cite_rows[variant]
        if not (
            int(native["papers"])
            == int(embed["benchmark_tasks"])
            == int(cite["benchmark_tasks"])
            == 500
        ):
            raise ValueError(f"benchmark task count mismatch for {variant}")
        if not (
            int(native["incomplete_papers"]) == 0
            and int(native["incomplete_regions"]) == 0
            and int(embed["empty_prediction_tasks"]) == 0
            and int(cite["empty_prediction_tasks"]) == 0
        ):
            raise ValueError(f"incomplete predictions for {variant}")
        run = run_by_variant[variant]
        summary_rows.append(
            {
                "variant": variant,
                "stage1_epoch": run["stage1_epoch"],
                "stage2_epoch": int(
                    json.loads(
                        (
                            Path(run["stage2_model_dir"]) / "metrics_summary.json"
                        ).read_text(encoding="utf-8")
                    )["best_epoch"]
                ),
                "fixed_threshold": run["fixed_threshold"],
                "p_at_2_percent": 100.0 * float(native["macro_precision_at_2"]),
                "r_at_2_percent": 100.0 * float(native["macro_recall_at_2"]),
                "f1_at_2_percent": 100.0 * float(native["macro_f1_at_2"]),
                "p_at_5_percent": 100.0 * float(native["macro_precision_at_5"]),
                "r_at_5_percent": 100.0 * float(native["macro_recall_at_5"]),
                "f1_at_5_percent": 100.0 * float(native["macro_f1_at_5"]),
                "p_at_10_percent": 100.0 * float(native["macro_precision_at_10"]),
                "r_at_10_percent": 100.0 * float(native["macro_recall_at_10"]),
                "f1_at_10_percent": 100.0 * float(native["macro_f1_at_10"]),
                "native_exact_f1_percent": 100.0
                * float(native["macro_f1_dedup"]),
                "native_embed_soft_f1_percent": float(
                    embed["macro_embed_soft_f1_percent"]
                ),
                "native_citegraph_soft_f1_percent": float(
                    cite["macro_citegraph_soft_f1_percent"]
                ),
                "native_size_mae": float(native["size_mae"]),
                "mean_predicted_size": float(native["avg_pred_size_dedup"]),
                "mean_gold_size": float(native["avg_gold_team_size"]),
                "papers_lt_2_predictions": int(
                    native["papers_with_fewer_than_2_predictions"]
                ),
                "papers_lt_5_predictions": int(
                    native["papers_with_fewer_than_5_predictions"]
                ),
                "papers_lt_10_predictions": int(
                    native["papers_with_fewer_than_10_predictions"]
                ),
            }
        )
    write_tsv(root / "summary.tsv", summary_rows)
    summary = {
        "dataset": "dblp",
        "formal_test_split": "test_2019_500_hist_ge5",
        "tasks": 500,
        "fixed_k_metric": (
            "macro exact P/R/F1; owner-only ranking truncated at K; "
            "precision denominator remains K when fewer than K owners exist"
        ),
        "native_size_metric": (
            "complete deduplicated region-owner team with no gold-size oracle"
        ),
        "embed_soft_threshold_cosine_distance": 0.3065,
        "citegraph_louvain_resolution": 1.5,
        "test_time_parameter_tuning": False,
        "rows": summary_rows,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
