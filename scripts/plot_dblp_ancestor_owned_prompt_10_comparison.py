#!/usr/bin/env python3
"""Plot DBLP prompt smoke results plus matched-budget whole-task baselines."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt


FLAT_ROOT = Path("outputs/dblp_prompt_grounded_balanced_10_raw_max_weighted")
HYBRID_ROOT = Path("outputs/dblp_prompt_grounded_ancestor_owned_10_raw_max_weighted")
INPUTS = {
    "raw_v3": FLAT_ROOT / "v3_baseline/official_test/topm_union_summary.tsv",
    "raw_flat": FLAT_ROOT / "grounded_balanced/official_test/topm_union_summary.tsv",
    "raw_hybrid": HYBRID_ROOT / "hybrid/official_test/topm_union_summary.tsv",
    "projected_v3": (
        FLAT_ROOT
        / "v3_baseline_v7_epoch8_projected/official_test/topm_union_summary.tsv"
    ),
    "projected_flat": (
        FLAT_ROOT
        / "grounded_balanced_v7_epoch8_projected/official_test/topm_union_summary.tsv"
    ),
    "projected_hybrid": (
        HYBRID_ROOT
        / "hybrid_v7_epoch8_projected/official_test/topm_union_summary.tsv"
    ),
}
BASELINE_INPUTS = {
    "raw_root": (
        HYBRID_ROOT
        / "matched_baselines/raw_root/paired_per_task_matched_budget.tsv"
    ),
    "raw_task": (
        HYBRID_ROOT
        / "matched_baselines/raw_task/paired_per_task_matched_budget.tsv"
    ),
    "projected_root": (
        HYBRID_ROOT
        / "matched_baselines/projected_root/paired_per_task_matched_budget.tsv"
    ),
    "projected_task": (
        HYBRID_ROOT
        / "matched_baselines/projected_task/paired_per_task_matched_budget.tsv"
    ),
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    series = {name: read_tsv(path) for name, path in INPUTS.items()}
    baselines = {name: read_tsv(path) for name, path in BASELINE_INPUTS.items()}
    m_grid = [int(row["m"]) for row in series["raw_v3"]]
    for name, rows in series.items():
        if [int(row["m"]) for row in rows] != m_grid:
            raise ValueError(f"M grid differs for {name}")
        if any(int(row["papers"]) != 10 for row in rows):
            raise ValueError(f"{name} is not a 10-task result")
        if any(int(row["candidate_authors"]) != 1898 for row in rows):
            raise ValueError(f"{name} does not use the 1,898-author pool")
        if any(int(row["total_gold"]) != 37 for row in rows):
            raise ValueError(f"{name} does not use the same 37 gold appearances")
    for name, rows in baselines.items():
        if [int(row["m"]) for row in rows] != m_grid:
            raise ValueError(f"M grid differs for {name}")
        if any(int(row["papers"]) != 10 for row in rows):
            raise ValueError(f"{name} is not a 10-task result")
        if any(int(row["total_gold"]) != 37 for row in rows):
            raise ValueError(f"{name} does not use the same 37 gold appearances")
        prefix = "projected" if name.startswith("projected") else "raw"
        hybrid_rows = series[f"{prefix}_hybrid"]
        for baseline_row, hybrid_row in zip(rows, hybrid_rows):
            if abs(
                float(baseline_row["avg_matched_budget"])
                - float(hybrid_row["avg_pred_size"])
            ) > 1e-9:
                raise ValueError(f"{name} does not match hybrid candidate budgets")

    points: list[dict[str, object]] = []
    for idx, m in enumerate(m_grid):
        row: dict[str, object] = {"m": m, "papers": 10, "total_gold": 37}
        for name, rows in series.items():
            value = rows[idx]
            row[f"{name}_avg_budget"] = float(value["avg_pred_size"])
            row[f"{name}_micro_recall_pct"] = 100.0 * float(value["micro_recall"])
            row[f"{name}_hits"] = int(value["total_hits"])
        for name, rows in baselines.items():
            value = rows[idx]
            row[f"{name}_avg_budget"] = float(value["avg_matched_budget"])
            row[f"{name}_micro_recall_pct"] = (
                100.0 * float(value["whole_task_matched_micro_recall"])
            )
            row[f"{name}_hits"] = int(value["whole_task_matched_hits"])
        row["raw_hybrid_minus_v3_points"] = (
            float(row["raw_hybrid_micro_recall_pct"])
            - float(row["raw_v3_micro_recall_pct"])
        )
        row["raw_hybrid_minus_flat_points"] = (
            float(row["raw_hybrid_micro_recall_pct"])
            - float(row["raw_flat_micro_recall_pct"])
        )
        row["projected_hybrid_minus_v3_points"] = (
            float(row["projected_hybrid_micro_recall_pct"])
            - float(row["projected_v3_micro_recall_pct"])
        )
        points.append(row)

    out_dir = HYBRID_ROOT / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "comparison_points.tsv", points)

    styles = {
        "v3": {
            "label": "Old v3",
            "color": "#e1817d",
            "marker": "^",
            "linestyle": "-.",
        },
        "flat": {
            "label": "Flat strict prompt",
            "color": "#8c8c8c",
            "marker": "D",
            "linestyle": ":",
        },
        "hybrid": {
            "label": "Strict + ancestor ownership",
            "color": "#d62728",
            "marker": "o",
            "linestyle": "-",
        },
    }
    baseline_styles = {
        "root": {
            "label": "Root role only (matched B)",
            "color": "#1f77b4",
            "marker": "s",
            "linestyle": "--",
        },
        "task": {
            "label": "Title + abstract only (matched B)",
            "color": "#2ca02c",
            "marker": "X",
            "linestyle": "--",
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for ax, prefix, title in [
        (axes[0], "raw", "Raw embedding space"),
        (axes[1], "projected", "V7 epoch-8 projected space"),
    ]:
        for variant in ("v3", "flat", "hybrid"):
            rows = series[f"{prefix}_{variant}"]
            ax.plot(
                [float(row["avg_pred_size"]) for row in rows],
                [100.0 * float(row["micro_recall"]) for row in rows],
                linewidth=2.5,
                markersize=7,
                **styles[variant],
            )
        hybrid_rows = series[f"{prefix}_hybrid"]
        hybrid_x = [float(row["avg_pred_size"]) for row in hybrid_rows]
        for baseline in ("root", "task"):
            rows = baselines[f"{prefix}_{baseline}"]
            ax.plot(
                hybrid_x,
                [
                    100.0 * float(row["whole_task_matched_micro_recall"])
                    for row in rows
                ],
                linewidth=2.2,
                markersize=6,
                **baseline_styles[baseline],
            )
        for m, result in zip(m_grid, hybrid_rows):
            ax.annotate(
                f"M={m}",
                (
                    float(result["avg_pred_size"]),
                    100.0 * float(result["micro_recall"]),
                ),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Candidate budget B per task (actual mean, log scale)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("Micro recall (%)")
    fig.suptitle(
        "DBLP first 10 official-test tasks: prompt ablation and whole-task baselines",
        fontsize=16,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "ancestor_owned_prompt_comparison.png", dpi=240)
    fig.savefig(out_dir / "ancestor_owned_prompt_comparison.pdf")
    plt.close(fig)

    print(f"points={out_dir / 'comparison_points.tsv'}")
    print(f"png={out_dir / 'ancestor_owned_prompt_comparison.png'}")
    print(f"pdf={out_dir / 'ancestor_owned_prompt_comparison.pdf'}")


if __name__ == "__main__":
    main()
