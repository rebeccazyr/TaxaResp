#!/usr/bin/env python3
"""Plot raw and dev-selected Stage-1 node-union/LLM-root recall at matched budgets."""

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


RAW_DEFAULT = Path(
    "outputs/stage1_candidate_recall_budget_matched_v3_gpt5mini_raw_max_weighted_"
    "llm_root_official_test_500_closed_pool/paired_per_task_matched_budget.tsv"
)
PROJECTED_DEFAULT = Path(
    "outputs/stage1_candidate_recall_budget_matched_v3_gpt5mini_v7_dev_selected_epoch8_"
    "max_weighted_llm_root_official_test_500_closed_pool/paired_per_task_matched_budget.tsv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-paired-tsv", default=str(RAW_DEFAULT))
    parser.add_argument("--projected-paired-tsv", default=str(PROJECTED_DEFAULT))
    parser.add_argument("--projected-version", default="V7")
    parser.add_argument("--selected-epoch", type=int, default=8)
    parser.add_argument(
        "--out-dir",
        default=(
            "outputs/stage1_candidate_recall_v3_max_weighted_raw_vs_v7_"
            "dev_selected_epoch8_four_lines"
        ),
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


def arrays(rows: Sequence[Mapping[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ordered = sorted(rows, key=lambda row: int(row["m"]))
    m = np.asarray([int(row["m"]) for row in ordered], dtype=np.int32)
    budget = np.asarray([float(row["avg_matched_budget"]) for row in ordered], dtype=np.float64)
    node = np.asarray([100.0 * float(row["node_union_micro_recall"]) for row in ordered])
    root = np.asarray([100.0 * float(row["whole_task_matched_micro_recall"]) for row in ordered])
    return m, budget, node, root


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    projected_version = str(args.projected_version).strip()
    if not projected_version:
        raise ValueError("projected version label must not be empty")
    projected_version_slug = projected_version.lower().replace(" ", "_")

    raw_rows = read_tsv(Path(args.raw_paired_tsv))
    projected_rows = read_tsv(Path(args.projected_paired_tsv))
    raw_m, raw_budget, raw_node, raw_root = arrays(raw_rows)
    projected_m, projected_budget, projected_node, projected_root = arrays(projected_rows)
    if not np.array_equal(raw_m, projected_m):
        raise ValueError("raw and projected M grids do not match")
    if any(int(row["papers"]) != 500 for row in [*raw_rows, *projected_rows]):
        raise ValueError("four-line formal plot requires complete 500-paper results")

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.plot(
        raw_budget,
        raw_node,
        color="#e78a8a",
        linewidth=2.0,
        linestyle="-.",
        marker="^",
        markersize=6,
        label="Raw max-weighted v3 node-union",
        zorder=3,
    )
    ax.plot(
        raw_budget,
        raw_root,
        color="#858585",
        linewidth=2.0,
        linestyle=":",
        marker="D",
        markersize=5.5,
        label="Raw v3 LLM-root (matched count)",
        zorder=2,
    )
    ax.plot(
        projected_budget,
        projected_node,
        color="#d62728",
        linewidth=2.7,
        linestyle="-",
        marker="o",
        markersize=7,
        label=(
            f"{projected_version} dev-selected epoch-{args.selected_epoch} "
            "max-weighted v3 node-union"
        ),
        zorder=5,
    )
    ax.plot(
        projected_budget,
        projected_root,
        color="#111111",
        linewidth=2.5,
        linestyle="--",
        marker="s",
        markersize=6.5,
        label=(
            f"{projected_version} epoch-{args.selected_epoch} projected v3 LLM-root "
            "(matched count)"
        ),
        zorder=4,
    )

    for m, x, y in zip(projected_m, projected_budget, projected_node):
        ax.annotate(
            f"M={int(m)}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#8f1d1d",
        )

    all_x = np.concatenate([raw_budget, projected_budget])
    all_y = np.concatenate([raw_node, raw_root, projected_node, projected_root])
    ax.set_xscale("log", base=2)
    ticks = [10, 20, 50, 100, 250]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(value) for value in ticks])
    ax.set_xlim(float(all_x.min()) * 0.82, float(all_x.max()) * 1.08)
    lower_y = 5.0 * np.floor((float(all_y.min()) - 3.0) / 5.0)
    upper_y = 5.0 * np.ceil((float(all_y.max()) + 2.0) / 5.0)
    ax.set_ylim(max(0.0, lower_y), min(100.0, upper_y))
    ax.set_xlabel("Candidate budget B per task (log scale)")
    ax.set_ylabel("Micro recall (%)")
    ax.set_title(
        f"Max-weighted v3 candidate recall before and after {projected_version} "
        f"dev-selected epoch-{args.selected_epoch} projection"
    )
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    output_stem = (
        f"v3_max_weighted_raw_vs_{projected_version_slug}_dev_selected_"
        f"epoch{args.selected_epoch}_four_lines"
    )
    fig.savefig(out_dir / f"{output_stem}.png", dpi=240)
    fig.savefig(out_dir / f"{output_stem}.pdf")
    plt.close(fig)

    comparison_rows: list[dict[str, object]] = []
    for idx, m in enumerate(raw_m):
        comparison_rows.append(
            {
                "m": int(m),
                "raw_avg_budget": float(raw_budget[idx]),
                "selected_epoch_avg_budget": float(projected_budget[idx]),
                "raw_max_weighted_node_recall_pct": float(raw_node[idx]),
                "selected_epoch_max_weighted_node_recall_pct": float(projected_node[idx]),
                "node_projection_delta_pct_points": float(projected_node[idx] - raw_node[idx]),
                "raw_llm_root_recall_pct": float(raw_root[idx]),
                "selected_epoch_projected_llm_root_recall_pct": float(projected_root[idx]),
                "root_projection_delta_pct_points": float(projected_root[idx] - raw_root[idx]),
            }
        )
    write_tsv(out_dir / f"{output_stem}.tsv", comparison_rows)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "raw_paired_tsv": args.raw_paired_tsv,
                "projected_paired_tsv": args.projected_paired_tsv,
                "projected_version": projected_version,
                "selected_epoch": args.selected_epoch,
                "papers": 500,
                "protocol": (
                    "The checkpoint was selected once on the fixed development protocol. "
                    "The official test set was then evaluated once. Each raw/projected "
                    "LLM-root point uses the exact per-task candidate counts of its "
                    "corresponding raw/projected node-union method."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "breakpoints": len(raw_m)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
