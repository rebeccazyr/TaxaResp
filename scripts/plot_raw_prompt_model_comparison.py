#!/usr/bin/env python3
"""Plot raw-space role-model node-union curves with matched single-query baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_STYLES = {
    "gpt41mini": ("GPT-4.1 mini", "#4c78a8", "o", "-"),
    "gpt5mini": ("GPT-5 mini", "#d62728", "o", "-"),
    "gpt5": ("GPT-5", "#2ca02c", "^", "-"),
    "gptoss": ("GPT-OSS-120B", "#9467bd", "D", "-"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dblp", "uspto"), required=True)
    parser.add_argument(
        "--gpt41mini-summary",
        default="",
        help="Optional GPT-4.1 mini summary. Omit it for the three-model plot.",
    )
    parser.add_argument("--gpt5mini-summary", required=True)
    parser.add_argument("--gpt5-summary", required=True)
    parser.add_argument("--gptoss-summary", required=True)
    parser.add_argument("--root-paired", required=True)
    parser.add_argument("--task-paired", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def node_points(path: Path) -> list[dict[str, float | int]]:
    rows = read_tsv(path)
    points = [
        {
            "m": int(row["m"]),
            "budget": float(row["avg_pred_size"]),
            "recall": 100.0 * float(row["micro_recall"]),
        }
        for row in rows
    ]
    return sorted(points, key=lambda row: int(row["m"]))


def baseline_points(path: Path) -> list[dict[str, float | int]]:
    rows = read_tsv(path)
    points = [
        {
            "m": int(row["m"]),
            "budget": float(row["avg_matched_budget"]),
            "recall": 100.0 * float(row["whole_task_matched_micro_recall"]),
        }
        for row in rows
    ]
    return sorted(points, key=lambda row: int(row["m"]))


def validate_grids(series: Sequence[tuple[str, list[dict[str, float | int]]]]) -> list[int]:
    grids = [[int(point["m"]) for point in points] for _, points in series]
    if not grids or any(grid != grids[0] for grid in grids[1:]):
        raise ValueError(f"M grids do not match: {[(name, grid) for (name, _), grid in zip(series, grids)]}")
    return grids[0]


def main() -> None:
    args = parse_args()
    summary_specs = []
    if args.gpt41mini_summary:
        summary_specs.append(("gpt41mini", Path(args.gpt41mini_summary)))
    summary_specs.extend(
        (
            ("gpt5mini", Path(args.gpt5mini_summary)),
            ("gpt5", Path(args.gpt5_summary)),
            ("gptoss", Path(args.gptoss_summary)),
        )
    )
    model_series = [
        (MODEL_STYLES[key][0], node_points(path), MODEL_STYLES[key], path)
        for key, path in summary_specs
    ]
    root = baseline_points(Path(args.root_paired))
    task = baseline_points(Path(args.task_paired))
    validate_grids(
        [(label, points) for label, points, _, _ in model_series]
        + [("root", root), ("task", task)]
    )

    # The two single-query baselines are paired against GPT-5 mini's per-task
    # union sizes.  Their reported average budgets must therefore share its x.
    gpt5mini_points = next(
        points for label, points, _, _ in model_series if label == "GPT-5 mini"
    )
    if not np.allclose(
        [float(point["budget"]) for point in root],
        [float(point["budget"]) for point in gpt5mini_points],
    ):
        raise ValueError("root-only matched budgets do not equal GPT-5 mini node-union budgets")
    if not np.allclose(
        [float(point["budget"]) for point in task],
        [float(point["budget"]) for point in gpt5mini_points],
    ):
        raise ValueError("original-text matched budgets do not equal GPT-5 mini node-union budgets")

    dataset_label = "DBLP" if args.dataset == "dblp" else "USPTO"
    team_label = "authors" if args.dataset == "dblp" else "inventors"
    fig, ax = plt.subplots(figsize=(11.2, 6.5))
    for label, points, (_, color, marker, linestyle), _ in model_series:
        ax.plot(
            [float(point["budget"]) for point in points],
            [float(point["recall"]) for point in points],
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=2.25,
            markersize=6.5,
            label=f"{label}: max-weighted node-union",
            zorder=3,
        )
    ax.plot(
        [float(point["budget"]) for point in root],
        [float(point["recall"]) for point in root],
        color="#222222",
        marker="s",
        linestyle="--",
        linewidth=2.15,
        markersize=6,
        label="GPT-5 mini root only (single node; same per-task B)",
        zorder=2,
    )
    ax.plot(
        [float(point["budget"]) for point in task],
        [float(point["recall"]) for point in task],
        color="#7f7f7f",
        marker="P",
        linestyle=":",
        linewidth=2.35,
        markersize=7,
        label="Title + abstract only (single query; same per-task B)",
        zorder=2,
    )

    for point in gpt5mini_points:
        ax.annotate(
            f"M={int(point['m'])}",
            (float(point["budget"]), float(point["recall"])),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#8f1d1d",
        )

    all_points = [
        point
        for _, points, _, _ in model_series
        for point in points
    ] + root + task
    all_x = np.asarray([float(point["budget"]) for point in all_points])
    all_y = np.asarray([float(point["recall"]) for point in all_points])
    ax.set_xscale("log", base=2)
    tick_values = [5, 10, 20, 50, 100, 250, 500]
    visible_ticks = [tick for tick in tick_values if all_x.min() * 0.8 <= tick <= all_x.max() * 1.2]
    ax.set_xticks(visible_ticks)
    ax.set_xticklabels([str(tick) for tick in visible_ticks])
    ax.set_xlim(max(1.0, float(all_x.min()) * 0.82), float(all_x.max()) * 1.08)
    lower_y = max(0.0, 5.0 * np.floor((float(all_y.min()) - 4.0) / 5.0))
    upper_y = min(100.0, 5.0 * np.ceil((float(all_y.max()) + 3.0) / 5.0))
    ax.set_ylim(lower_y, upper_y)
    ax.set_xlabel("Actual candidate budget B per task (log scale)")
    ax.set_ylabel(f"Micro recall of gold {team_label} (%)")
    ax.set_title(
        f"{dataset_label}: raw embedding-space candidate recall on the first 10 formal-test tasks"
    )
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.75, alpha=0.85)
    ax.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.5, alpha=0.7)
    legend_columns = 1 if args.dataset == "dblp" else 2
    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=8.0,
        ncol=legend_columns,
    )
    fig.tight_layout()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_count = len(model_series)
    stem = f"{args.dataset}_raw_prompt_{model_count}model_comparison_10"
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=260)
    fig.savefig(pdf_path)
    plt.close(fig)

    manifest = {
        "dataset": args.dataset,
        "tasks": 10,
        "space": "raw text-embedding-3-small",
        "node_protocol": "max-weighted minimal-tree node-union",
        "single_query_protocol": (
            "one ranking per task; for each M retrieve exactly the per-task candidate "
            "count produced by the GPT-5 mini node-union"
        ),
        "model_series": {
            label: {"summary_tsv": str(path), "points": points}
            for label, points, _, path in model_series
        },
        "root_only": {"paired_tsv": args.root_paired, "points": root},
        "original_text_only": {"paired_tsv": args.task_paired, "points": task},
        "png": str(png_path),
        "pdf": str(pdf_path),
    }
    (out_dir / f"{stem}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
