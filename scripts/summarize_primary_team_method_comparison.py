#!/usr/bin/env python3
"""Join exact, embedding-soft, and CiteGraph-soft primary team metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PRIMARY_VARIANTS = {
    "natural_team",
    "full_stored_ranking",
    "large_weight:full_team",
    "strict_connected:full_team",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("DBLP", "USPTO"))
    parser.add_argument(
        "--embed-metrics",
        default="outputs/embed_soft_f1_prediction_files/metrics_summary.tsv",
    )
    parser.add_argument(
        "--citegraph-metrics",
        default="outputs/citegraph_soft_f1_prediction_files/metrics_summary.tsv",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write an empty comparison: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def primary_rows(
    path: Path,
    dataset: str,
) -> dict[tuple[str, str, str], dict[str, str]]:
    result: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in read_tsv(path):
        if row["dataset"] != dataset or row["variant"] not in PRIMARY_VARIANTS:
            continue
        key = (row["prediction_file"], row["method"], row["variant"])
        if key in result:
            raise ValueError(f"duplicate primary row in {path}: {key}")
        result[key] = row
    if not result:
        raise ValueError(f"no primary {dataset} rows in {path}")
    return result


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def main() -> None:
    args = parse_args()
    embed_path = Path(args.embed_metrics)
    cite_path = Path(args.citegraph_metrics)
    out_dir = Path(args.out_dir)
    embed = primary_rows(embed_path, args.dataset)
    cite = primary_rows(cite_path, args.dataset)
    require_equal("primary row keys", set(embed), set(cite))

    rows: list[dict[str, Any]] = []
    for key in sorted(cite, key=lambda value: (value[1].lower(), value[2])):
        cite_row = cite[key]
        embed_row = embed[key]
        for field in (
            "source_tasks",
            "missing_source_tasks",
            "tasks",
            "tasks_with_predictions",
            "empty_prediction_tasks",
            "total_predictions",
            "total_gold",
            "total_exact_hits",
        ):
            require_equal(
                f"{key} {field}",
                int(embed_row[field]),
                int(cite_row[field]),
            )
        tasks = int(cite_row["tasks"])
        rows.append(
            {
                "dataset": args.dataset,
                "method": cite_row["method"],
                "prediction_variant": cite_row["variant"],
                "prediction_file": cite_row["prediction_file"],
                "tasks": tasks,
                "tasks_with_predictions": int(cite_row["tasks_with_predictions"]),
                "empty_prediction_tasks": int(cite_row["empty_prediction_tasks"]),
                "mean_prediction_count": int(cite_row["total_predictions"]) / tasks,
                "mean_gold_count": int(cite_row["total_gold"]) / tasks,
                "macro_exact_precision_percent": 100.0
                * float(cite_row["macro_exact_precision"]),
                "macro_exact_recall_percent": 100.0
                * float(cite_row["macro_exact_recall"]),
                "macro_exact_f1_percent": 100.0
                * float(cite_row["macro_exact_f1"]),
                "macro_embed_soft_precision_percent": 100.0
                * float(embed_row["macro_embed_soft_precision"]),
                "macro_embed_soft_recall_percent": 100.0
                * float(embed_row["macro_embed_soft_recall"]),
                "macro_embed_soft_f1_percent": 100.0
                * float(embed_row["macro_embed_soft_f1"]),
                "macro_citegraph_soft_precision_percent": 100.0
                * float(cite_row["macro_citegraph_soft_precision"]),
                "macro_citegraph_soft_recall_percent": 100.0
                * float(cite_row["macro_citegraph_soft_recall"]),
                "macro_citegraph_soft_f1_percent": 100.0
                * float(cite_row["macro_citegraph_soft_f1"]),
                "embed_missing_prediction_vector_occurrences": int(
                    embed_row["missing_prediction_vector_occurrences"]
                ),
                "embed_missing_gold_vector_occurrences": int(
                    embed_row["missing_gold_vector_occurrences"]
                ),
                "citegraph_missing_prediction_block_occurrences": int(
                    cite_row["missing_prediction_block_occurrences"]
                ),
                "citegraph_missing_gold_block_occurrences": int(
                    cite_row["missing_gold_block_occurrences"]
                ),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "primary_team_method_comparison.tsv", rows)
    summary = {
        "dataset": args.dataset.lower(),
        "embed_metrics": str(embed_path),
        "citegraph_metrics": str(cite_path),
        "comparison_scope": (
            "Each method's primary stored team variant. Prediction counts are "
            "reported because ranked baselines and native variable-size teams "
            "do not necessarily emit the same number of experts."
        ),
        "rows": rows,
    }
    (out_dir / "primary_team_method_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
