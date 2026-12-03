#!/usr/bin/env python3
"""Plot the paired 10-task DBLP prompt/projection candidate-recall smoke test."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt


ROOT = Path("outputs/dblp_prompt_grounded_balanced_10_raw_max_weighted")
DEFAULT_INPUTS = {
    "raw_v3": ROOT / "v3_baseline/official_test/topm_union_summary.tsv",
    "projected_v3": (
        ROOT / "v3_baseline_v7_epoch8_projected/official_test/topm_union_summary.tsv"
    ),
    "raw_grounded": (
        ROOT / "grounded_balanced/official_test/topm_union_summary.tsv"
    ),
    "projected_grounded": (
        ROOT
        / "grounded_balanced_v7_epoch8_projected/official_test/topm_union_summary.tsv"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in DEFAULT_INPUTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", default=str(path))
    parser.add_argument("--out-dir", default=str(ROOT / "comparison"))
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    paths = {
        name: Path(getattr(args, name))
        for name in DEFAULT_INPUTS
    }
    series = {name: read_tsv(path) for name, path in paths.items()}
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

    comparison_rows: list[dict[str, object]] = []
    for idx, m in enumerate(m_grid):
        values = {name: rows[idx] for name, rows in series.items()}
        row: dict[str, object] = {"m": m, "papers": 10, "total_gold": 37}
        for name, value in values.items():
            row[f"{name}_avg_budget"] = float(value["avg_pred_size"])
            row[f"{name}_micro_recall"] = float(value["micro_recall"])
            row[f"{name}_micro_recall_pct"] = 100.0 * float(value["micro_recall"])
            row[f"{name}_hits"] = int(value["total_hits"])
        row["raw_prompt_delta_points"] = (
            100.0
            * (
                float(values["raw_grounded"]["micro_recall"])
                - float(values["raw_v3"]["micro_recall"])
            )
        )
        row["projected_prompt_delta_points"] = (
            100.0
            * (
                float(values["projected_grounded"]["micro_recall"])
                - float(values["projected_v3"]["micro_recall"])
            )
        )
        comparison_rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "comparison_points.tsv", comparison_rows)

    styles = {
        "raw_v3": {
            "label": "Raw max-weighted v3 node-union",
            "color": "#e88b87",
            "marker": "^",
            "linestyle": "-.",
        },
        "projected_v3": {
            "label": "V7 epoch-8 projected v3 node-union",
            "color": "#d62728",
            "marker": "o",
            "linestyle": "-",
        },
        "raw_grounded": {
            "label": "Raw selected-prompt node-union",
            "color": "#8c8c8c",
            "marker": "D",
            "linestyle": ":",
        },
        "projected_grounded": {
            "label": "V7 epoch-8 projected selected-prompt node-union",
            "color": "#111111",
            "marker": "s",
            "linestyle": "--",
        },
    }

    fig, ax = plt.subplots(figsize=(12, 6.8))
    for name, rows in series.items():
        ax.plot(
            [float(row["avg_pred_size"]) for row in rows],
            [100.0 * float(row["micro_recall"]) for row in rows],
            linewidth=2.5,
            markersize=7,
            **styles[name],
        )
    for row in comparison_rows:
        ax.annotate(
            f"M={row['m']}",
            (
                float(row["projected_grounded_avg_budget"]),
                float(row["projected_grounded_micro_recall_pct"]),
            ),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Candidate budget B per task (actual mean, log scale)")
    ax.set_ylabel("Micro recall (%)")
    ax.set_title(
        "DBLP official-test first 10 tasks: selected prompt vs v3 "
        "(max-weighted node-union)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "candidate_recall_comparison.png", dpi=240)
    fig.savefig(out_dir / "candidate_recall_comparison.pdf")
    plt.close(fig)

    print(f"points={out_dir / 'comparison_points.tsv'}")
    print(f"png={out_dir / 'candidate_recall_comparison.png'}")
    print(f"pdf={out_dir / 'candidate_recall_comparison.pdf'}")


if __name__ == "__main__":
    main()
