#!/usr/bin/env python3
"""Combine one Stage-2 formal run's exact and soft team metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", required=True, choices=("DBLP", "USPTO"))
    parser.add_argument("--formal-test-split", required=True)
    parser.add_argument("--stage1-epoch", required=True, type=int)
    parser.add_argument("--stage2-epoch", required=True, type=int)
    parser.add_argument("--fixed-threshold", required=True, type=float)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def one_row(path: Path) -> dict[str, str]:
    rows = read_tsv(path)
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def write_tsv(path: Path, row: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def require_close(label: str, actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    native = one_row(root / "metrics_summary.tsv")
    embed = one_row(root / "embed_soft_f1" / "primary_metrics.tsv")
    cite = one_row(root / "citegraph_soft_f1" / "primary_metrics.tsv")
    embed_audit = one_row(
        root / "embed_soft_f1" / "prediction_file_audit.tsv"
    )
    cite_audit = one_row(
        root / "citegraph_soft_f1" / "prediction_file_audit.tsv"
    )

    require_equal("embed dataset", embed["dataset"], args.dataset)
    require_equal("citegraph dataset", cite["dataset"], args.dataset)
    require_equal("embed variant", embed["variant"], "natural_team")
    require_equal("citegraph variant", cite["variant"], "natural_team")
    require_equal("native tasks", int(native["papers"]), 500)
    require_equal("embed tasks", int(embed["benchmark_tasks"]), 500)
    require_equal("citegraph tasks", int(cite["benchmark_tasks"]), 500)
    require_equal("native incomplete papers", int(native["incomplete_papers"]), 0)
    require_equal("native incomplete regions", int(native["incomplete_regions"]), 0)
    require_equal("embed empty predictions", int(embed["empty_prediction_tasks"]), 0)
    require_equal("citegraph empty predictions", int(cite["empty_prediction_tasks"]), 0)
    require_equal(
        "embed/citegraph prediction count",
        int(embed["total_predictions"]),
        int(cite["total_predictions"]),
    )
    require_equal(
        "native/embed prediction count",
        int(native["total_pred_dedup"]),
        int(embed["total_predictions"]),
    )
    require_equal(
        "native/embed gold count",
        int(native["total_gold"]),
        int(embed["total_gold"]),
    )
    require_close(
        "native/citegraph exact macro F1",
        100.0 * float(native["macro_f1_dedup"]),
        float(cite["macro_exact_f1_percent"]),
    )
    for name, audit in (("embed", embed_audit), ("citegraph", cite_audit)):
        require_equal(f"{name} source rows", int(audit["source_rows"]), 500)
        require_equal(f"{name} source unique tasks", int(audit["source_unique_tasks"]), 500)
        require_equal(f"{name} missing tasks", int(audit["missing_canonical_tasks"]), 0)
        require_equal(f"{name} unknown tasks", int(audit["unknown_source_tasks"]), 0)
        require_equal(f"{name} gold mismatches", int(audit["ground_truth_mismatches"]), 0)

    summary_row = {
        "dataset": args.dataset.lower(),
        "formal_test_split": args.formal_test_split,
        "tasks": int(native["papers"]),
        "stage1_epoch": args.stage1_epoch,
        "stage2_epoch": args.stage2_epoch,
        "fixed_threshold": args.fixed_threshold,
        "p_at_2_percent": 100.0 * float(native["macro_precision_at_2"]),
        "r_at_2_percent": 100.0 * float(native["macro_recall_at_2"]),
        "f1_at_2_percent": 100.0 * float(native["macro_f1_at_2"]),
        "p_at_5_percent": 100.0 * float(native["macro_precision_at_5"]),
        "r_at_5_percent": 100.0 * float(native["macro_recall_at_5"]),
        "f1_at_5_percent": 100.0 * float(native["macro_f1_at_5"]),
        "p_at_10_percent": 100.0 * float(native["macro_precision_at_10"]),
        "r_at_10_percent": 100.0 * float(native["macro_recall_at_10"]),
        "f1_at_10_percent": 100.0 * float(native["macro_f1_at_10"]),
        "native_exact_macro_precision_percent": 100.0
        * float(native["macro_precision_dedup"]),
        "native_exact_macro_recall_percent": 100.0
        * float(native["macro_recall_dedup"]),
        "native_exact_macro_f1_percent": 100.0 * float(native["macro_f1_dedup"]),
        "native_exact_micro_precision_percent": 100.0
        * float(native["micro_precision_dedup"]),
        "native_exact_micro_recall_percent": 100.0
        * float(native["micro_recall_dedup"]),
        "native_exact_micro_f1_percent": 100.0 * float(native["micro_f1_dedup"]),
        "native_embed_soft_macro_precision_percent": float(
            embed["macro_embed_soft_precision_percent"]
        ),
        "native_embed_soft_macro_recall_percent": float(
            embed["macro_embed_soft_recall_percent"]
        ),
        "native_embed_soft_macro_f1_percent": float(
            embed["macro_embed_soft_f1_percent"]
        ),
        "native_embed_soft_micro_precision_percent": float(
            embed["micro_embed_soft_precision_percent"]
        ),
        "native_embed_soft_micro_recall_percent": float(
            embed["micro_embed_soft_recall_percent"]
        ),
        "native_embed_soft_micro_f1_percent": float(
            embed["micro_embed_soft_f1_percent"]
        ),
        "native_citegraph_soft_macro_precision_percent": float(
            cite["macro_citegraph_soft_precision_percent"]
        ),
        "native_citegraph_soft_macro_recall_percent": float(
            cite["macro_citegraph_soft_recall_percent"]
        ),
        "native_citegraph_soft_macro_f1_percent": float(
            cite["macro_citegraph_soft_f1_percent"]
        ),
        "native_citegraph_soft_micro_precision_percent": float(
            cite["micro_citegraph_soft_precision_percent"]
        ),
        "native_citegraph_soft_micro_recall_percent": float(
            cite["micro_citegraph_soft_recall_percent"]
        ),
        "native_citegraph_soft_micro_f1_percent": float(
            cite["micro_citegraph_soft_f1_percent"]
        ),
        "embed_soft_cosine_distance_threshold": float(
            embed["cosine_distance_threshold"]
        ),
        "citegraph_louvain_resolution": float(cite["louvain_resolution"]),
        "native_size_mae": float(native["size_mae"]),
        "mean_predicted_size": float(native["avg_pred_size_dedup"]),
        "mean_gold_size": float(native["avg_gold_team_size"]),
        "total_predictions": int(native["total_pred_dedup"]),
        "total_gold": int(native["total_gold"]),
        "total_exact_hits": int(native["total_hits_dedup"]),
        "missing_prediction_vectors": int(
            embed["missing_prediction_vector_occurrences"]
        ),
        "missing_gold_vectors": int(embed["missing_gold_vector_occurrences"]),
        "missing_prediction_blocks": int(
            cite["missing_prediction_block_occurrences"]
        ),
        "missing_gold_blocks": int(cite["missing_gold_block_occurrences"]),
        "test_time_parameter_tuning": False,
    }
    write_tsv(root / "summary.tsv", summary_row)

    summary = {
        "dataset": args.dataset.lower(),
        "formal_test_split": args.formal_test_split,
        "tasks": 500,
        "fixed_k_metric": (
            "Macro exact P/R/F1 over Hungarian-assigned region owners, "
            "truncated at K with precision denominator K."
        ),
        "native_size_metric": (
            "Complete deduplicated region-owner team with no gold-size oracle."
        ),
        "embed_soft_metric": (
            "Maximum-cardinality bipartite matching using exact IDs or "
            "expert mean-history cosine distance within the frozen threshold."
        ),
        "citegraph_soft_metric": (
            "Maximum-cardinality bipartite matching using exact IDs or shared "
            "frozen-resolution inventor citation Louvain block."
        ),
        "audit": {
            "source_tasks": 500,
            "missing_source_tasks": 0,
            "unknown_source_tasks": 0,
            "ground_truth_mismatches": 0,
            "empty_prediction_tasks": 0,
        },
        "row": summary_row,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
