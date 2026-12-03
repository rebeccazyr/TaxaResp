#!/usr/bin/env python3
"""Overlay weighted node-union methods with a budget-matched LLM-root baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_METHODS = (
    "gpt-5-mini / v3_retrieval (499)|"
    "outputs/topm_union_minimal_tree_official_test_499_v3_retrieval_gpt5mini/"
    "minimal_tree_link_weighted/official_test/topm_union_summary.tsv|#d62728;"
    "gpt-5-mini / v2_boundary (500)|"
    "outputs/topm_union_minimal_tree_official_test_500_v2_boundary_gpt5mini_weighted/"
    "minimal_tree_link/official_test/topm_union_summary.tsv|#1f77b4;"
    "gpt-5-mini / direct_style (500)|"
    "outputs/topm_union_minimal_tree_official_test_500_direct_style_gpt5mini_weighted/"
    "minimal_tree_link/official_test/topm_union_summary.tsv|#ff7f0e;"
    "gpt-oss-120b / direct_style (500)|"
    "outputs/topm_union_direct_style_minimal_tree_official_test_500_gptoss120b_weighted/"
    "minimal_tree_link/official_test/topm_union_summary.tsv|#2ca02c"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-curve",
        default=(
            "outputs/stage1_candidate_recall_budget_matched_v3_gpt5mini_weighted_llm_root_closed_pool/"
            "whole_task_recall_by_budget.tsv"
        ),
    )
    parser.add_argument(
        "--methods",
        default=DEFAULT_METHODS,
        help="Semicolon-separated label|summary_tsv|color specifications.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/stage1_candidate_recall_weighted_all_methods_llm_root_baseline",
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    method_specs = []
    for spec in str(args.methods).split(";"):
        label, summary_path, color = spec.split("|", 2)
        method_specs.append((label, Path(summary_path), color))

    baseline_rows = read_tsv(Path(args.baseline_curve))
    baseline_x = np.asarray([int(row["budget"]) for row in baseline_rows], dtype=np.int32)
    baseline_y = np.asarray([float(row["micro_recall_pct"]) for row in baseline_rows])

    combined_rows: list[dict[str, object]] = []
    max_budget = 1.0
    fig, ax = plt.subplots(figsize=(11.2, 6.1))
    for label, summary_path, color in method_specs:
        rows = read_tsv(summary_path)
        if not rows or any(row.get("node_weight_mode") != "weighted" for row in rows):
            raise ValueError(f"expected weighted node-union summary: {summary_path}")
        x = np.asarray([float(row["avg_pred_size"]) for row in rows])
        y = np.asarray([100.0 * float(row["micro_recall"]) for row in rows])
        max_budget = max(max_budget, float(x.max()))
        ax.plot(x, y, marker="o", linewidth=2.0, markersize=5.5, color=color, label=label)
        for row in rows:
            combined_rows.append(
                {
                    "method": label,
                    "m": int(row["m"]),
                    "papers": int(row["papers"]),
                    "candidate_authors": int(row["candidate_authors"]),
                    "node_weight_mode": row["node_weight_mode"],
                    "avg_candidate_budget": float(row["avg_pred_size"]),
                    "micro_recall_pct": 100.0 * float(row["micro_recall"]),
                    "source_summary": str(summary_path),
                }
            )

    baseline_limit = min(len(baseline_x), int(np.ceil(max_budget)))
    ax.plot(
        baseline_x[:baseline_limit],
        baseline_y[:baseline_limit],
        color="#111111",
        linewidth=2.2,
        linestyle="--",
        label="gpt-5-mini / v3 LLM root → expert mean (Top-B, 499)",
    )
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 5, 10, 20, 50, 100, 250]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(value) for value in ticks])
    ax.set_xlim(1, max_budget * 1.04)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Actual average candidate budget B per task (log scale)")
    ax.set_ylabel("Micro recall (%)")
    ax.set_title("FoS-weighted taxonomy retrieval vs. LLM-root whole-task retrieval")
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "weighted_node_union_vs_llm_root.png", dpi=240)
    fig.savefig(out_dir / "weighted_node_union_vs_llm_root.pdf")
    plt.close(fig)

    write_tsv(out_dir / "weighted_node_union_points.tsv", combined_rows)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "baseline_curve": args.baseline_curve,
                "baseline_query": "gpt-5-mini v3_retrieval generated __root__ description",
                "expert_representation": "normalized unweighted mean of all pre-2019 history-paper embeddings",
                "node_representation": "FoS-weighted mean of linked pre-2019 history-paper embeddings",
                "methods": [
                    {"label": label, "summary_tsv": str(path), "color": color}
                    for label, path, color in method_specs
                ],
                "note": (
                    "The primary red method and black baseline use the same 499-paper pool. "
                    "The three auxiliary colored curves use their existing 500-paper pools."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "methods": len(method_specs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
