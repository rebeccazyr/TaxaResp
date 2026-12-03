#!/usr/bin/env python3
"""Plot raw and Stage-1-projected budget-matched Top-M recall."""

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


DEFAULT_INPUT_DIR = Path(
    "outputs/topm_same_budget_gpt5mini_text_embedding_3_small_test500"
)
DEFAULT_SELECTION_DIR = Path("outputs/stage1_validation_selection")

SELECTION_SUBDIRS = {
    "dblp": "dblp_grounded_gpt5mini_text3small_v7_train3000",
    "uspto": "uspto_grounded_gpt5mini_text3small_v7_train3000",
}

DATASET_LABELS = {
    "dblp": ("DBLP", "papers", "authors"),
    "uspto": ("USPTO", "patents", "inventors"),
}

SERIES_STYLES = {
    "multi_node_raw": {
        "label": "Raw multi-node union",
        "color": "#e78a8a",
        "marker": "^",
        "linestyle": "-.",
    },
    "multi_node_projected": {
        "label": "Stage-1 projected multi-node union",
        "color": "#d62728",
        "marker": "o",
        "linestyle": "-",
    },
    "raw_text": {
        "label": "Raw title + abstract",
        "color": "#4c78a8",
        "marker": "^",
        "linestyle": "--",
    },
    "root_role_raw": {
        "label": "Raw GPT-5 mini root role",
        "color": "#858585",
        "marker": "D",
        "linestyle": ":",
    },
    "root_role_projected": {
        "label": "Stage-1 projected GPT-5 mini root role",
        "color": "#333333",
        "marker": "s",
        "linestyle": "--",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_INPUT_DIR / "figure"))
    parser.add_argument("--selection-dir", default=str(DEFAULT_SELECTION_DIR))
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty comparison table")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def keyed_by_m(rows: Sequence[Mapping[str, str]], path: Path) -> dict[int, Mapping[str, str]]:
    keyed = {int(row["m"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"duplicate M values in {path}")
    return keyed


def load_dataset(input_dir: Path, dataset: str) -> tuple[list[dict[str, object]], dict[str, object]]:
    dataset_dir = input_dir / dataset
    node_path = dataset_dir / "node_union/official_test/topm_union_summary.tsv"
    raw_path = dataset_dir / "raw_text_matched/paired_per_task_matched_budget.tsv"
    root_path = dataset_dir / "root_role_matched/paired_per_task_matched_budget.tsv"
    projected_node_path = (
        dataset_dir / "node_union_projected/official_test/topm_union_summary.tsv"
    )
    projected_root_path = (
        dataset_dir / "root_role_projected_matched/paired_per_task_matched_budget.tsv"
    )
    node_rows = keyed_by_m(read_tsv(node_path), node_path)
    raw_rows = keyed_by_m(read_tsv(raw_path), raw_path)
    root_rows = keyed_by_m(read_tsv(root_path), root_path)
    projected_node_rows = keyed_by_m(
        read_tsv(projected_node_path), projected_node_path
    )
    projected_root_rows = keyed_by_m(
        read_tsv(projected_root_path), projected_root_path
    )
    m_grid = sorted(node_rows)
    if (
        m_grid != sorted(raw_rows)
        or m_grid != sorted(root_rows)
        or m_grid != sorted(projected_node_rows)
        or m_grid != sorted(projected_root_rows)
    ):
        raise ValueError(f"M grids differ for {dataset}")

    rows: list[dict[str, object]] = []
    for m in m_grid:
        node = node_rows[m]
        raw = raw_rows[m]
        root = root_rows[m]
        projected_node = projected_node_rows[m]
        projected_root = projected_root_rows[m]
        budget = float(node["avg_pred_size"])
        raw_budget = float(raw["avg_matched_budget"])
        root_budget = float(root["avg_matched_budget"])
        projected_budget = float(projected_node["avg_pred_size"])
        projected_root_budget = float(projected_root["avg_matched_budget"])
        if not np.isclose(budget, raw_budget) or not np.isclose(budget, root_budget):
            raise ValueError(
                f"{dataset} M={m}: matched baselines do not use the node-union mean budget"
            )
        if not np.isclose(projected_budget, projected_root_budget):
            raise ValueError(
                f"{dataset} M={m}: projected root does not use the projected "
                "node-union mean budget"
            )
        node_recall = 100.0 * float(node["micro_recall"])
        raw_recall = 100.0 * float(raw["whole_task_matched_micro_recall"])
        root_recall = 100.0 * float(root["whole_task_matched_micro_recall"])
        projected_node_recall = 100.0 * float(projected_node["micro_recall"])
        projected_root_recall = (
            100.0 * float(projected_root["whole_task_matched_micro_recall"])
        )
        rows.append(
            {
                "dataset": dataset,
                "m": m,
                "tasks": int(node["papers"]),
                "candidate_experts": int(node["candidate_authors"]),
                "total_gold": int(node["total_gold"]),
                "raw_mean_matched_budget": budget,
                "projected_mean_matched_budget": projected_budget,
                "raw_multi_node_micro_recall_pct": node_recall,
                "projected_multi_node_micro_recall_pct": projected_node_recall,
                "raw_text_micro_recall_pct": raw_recall,
                "raw_root_role_micro_recall_pct": root_recall,
                "projected_root_role_micro_recall_pct": projected_root_recall,
                "projected_minus_raw_multi_node_pct_points": (
                    projected_node_recall - node_recall
                ),
                "projected_minus_raw_root_role_pct_points": (
                    projected_root_recall - root_recall
                ),
                "raw_multi_node_minus_raw_text_pct_points": node_recall - raw_recall,
                "raw_multi_node_minus_raw_root_role_pct_points": (
                    node_recall - root_recall
                ),
                "multi_node_minus_raw_text_macro_ci95_low_pct_points": (
                    100.0 * float(raw["paired_macro_difference_ci95_low"])
                ),
                "multi_node_minus_raw_text_macro_ci95_high_pct_points": (
                    100.0 * float(raw["paired_macro_difference_ci95_high"])
                ),
                "multi_node_minus_root_role_macro_ci95_low_pct_points": (
                    100.0 * float(root["paired_macro_difference_ci95_low"])
                ),
                "multi_node_minus_root_role_macro_ci95_high_pct_points": (
                    100.0 * float(root["paired_macro_difference_ci95_high"])
                ),
            }
        )

    metadata = {
        "dataset": dataset,
        "tasks": int(node_rows[m_grid[0]]["papers"]),
        "candidate_experts": int(node_rows[m_grid[0]]["candidate_authors"]),
        "total_gold": int(node_rows[m_grid[0]]["total_gold"]),
        "node_summary_tsv": str(node_path),
        "raw_text_paired_tsv": str(raw_path),
        "root_role_paired_tsv": str(root_path),
        "projected_node_summary_tsv": str(projected_node_path),
        "projected_root_role_paired_tsv": str(projected_root_path),
    }
    if metadata["tasks"] != 500:
        raise ValueError(f"{dataset} must contain 500 tasks, found {metadata['tasks']}")
    return rows, metadata


def plot(
    comparison_rows: Sequence[Mapping[str, object]],
    out_dir: Path,
    selected_epochs: Mapping[str, int],
) -> tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.27, top=0.80, wspace=0.12)

    for ax, dataset in zip(axes, ("dblp", "uspto")):
        rows = [row for row in comparison_rows if row["dataset"] == dataset]
        rows.sort(key=lambda row: int(row["m"]))
        raw_x = np.asarray(
            [float(row["raw_mean_matched_budget"]) for row in rows]
        )
        projected_x = np.asarray(
            [float(row["projected_mean_matched_budget"]) for row in rows]
        )
        values = {
            "multi_node_raw": np.asarray(
                [float(row["raw_multi_node_micro_recall_pct"]) for row in rows]
            ),
            "multi_node_projected": np.asarray(
                [float(row["projected_multi_node_micro_recall_pct"]) for row in rows]
            ),
            "raw_text": np.asarray(
                [float(row["raw_text_micro_recall_pct"]) for row in rows]
            ),
            "root_role_raw": np.asarray(
                [float(row["raw_root_role_micro_recall_pct"]) for row in rows]
            ),
            "root_role_projected": np.asarray(
                [float(row["projected_root_role_micro_recall_pct"]) for row in rows]
            ),
        }
        x_values = {
            "multi_node_raw": raw_x,
            "multi_node_projected": projected_x,
            "raw_text": raw_x,
            "root_role_raw": raw_x,
            "root_role_projected": projected_x,
        }
        for key in (
            "multi_node_raw",
            "multi_node_projected",
            "raw_text",
            "root_role_raw",
            "root_role_projected",
        ):
            style = SERIES_STYLES[key]
            ax.plot(
                x_values[key],
                values[key],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.35,
                markersize=6.5,
                markeredgewidth=0.9,
                zorder=4 if key == "multi_node_projected" else 2,
            )

        for idx, row in enumerate(rows):
            point_values = [values[key][idx] for key in values]
            if max(point_values) > 92.0:
                label_y = min(point_values) - 1.6
                vertical_alignment = "top"
            else:
                label_y = max(point_values) + 1.5
                vertical_alignment = "bottom"
            ax.annotate(
                f"M={int(row['m'])}",
                (projected_x[idx], label_y),
                ha="center",
                va=vertical_alignment,
                fontsize=8,
                color="#555555",
            )

        dataset_label, task_label, expert_label = DATASET_LABELS[dataset]
        tasks = int(rows[0]["tasks"])
        candidates = int(rows[0]["candidate_experts"])
        ax.set_title(
            f"{dataset_label}: {tasks} {task_label}, {candidates:,} candidate {expert_label}",
            fontsize=11.5,
            pad=10,
        )
        ax.set_xscale("log", base=2)
        all_x = np.concatenate([raw_x, projected_x])
        ticks = [5, 10, 20, 50, 100, 250]
        visible_ticks = [
            tick
            for tick in ticks
            if float(all_x.min()) * 0.75 <= tick <= float(all_x.max()) * 1.25
        ]
        ax.set_xticks(visible_ticks)
        ax.set_xticklabels([str(tick) for tick in visible_ticks])
        ax.set_xlim(float(all_x.min()) * 0.80, float(all_x.max()) * 1.10)
        ax.set_xlabel("Mean retrieved candidates per task, B (log scale)")
        ax.grid(True, which="major", color="#d8d8d8", linewidth=0.75, alpha=0.9)
        ax.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.5)

    axes[0].set_ylabel("Micro recall of gold team members (%)")
    all_y = np.asarray(
        [
            float(value)
            for row in comparison_rows
            for key, value in row.items()
            if key.endswith("_micro_recall_pct")
        ]
    )
    y_min = 5.0 * np.floor((float(all_y.min()) - 2.0) / 5.0)
    y_max = 5.0 * np.ceil((float(all_y.max()) + 2.0) / 5.0)
    axes[0].set_ylim(max(0.0, y_min), min(100.0, y_max))
    handles, labels = axes[0].get_legend_handles_labels()
    legend_order = [0, 3, 1, 4, 2]
    handles = [handles[idx] for idx in legend_order]
    labels = [labels[idx] for idx in legend_order]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=3.0,
        columnspacing=2.0,
    )
    fig.suptitle(
        "Budget-matched Top-M candidate recall on the formal 500-task test sets",
        fontsize=14.2,
        fontweight="medium",
        y=0.965,
    )
    fig.text(
        0.5,
        0.905,
        (
            "GPT-5 mini grounded roles + text-embedding-3-small; Stage-1 selected "
            f"on 2018 validation (DBLP e{selected_epochs['dblp']}; "
            f"USPTO e{selected_epochs['uspto']})\n"
            "Raw/projected root baselines match their corresponding multi-node union size"
        ),
        ha="center",
        va="center",
        fontsize=9.5,
        color="#444444",
    )

    png_path = out_dir / "topm_same_budget_recall_test500.png"
    pdf_path = out_dir / "topm_same_budget_recall_test500.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    selection_dir = Path(args.selection_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict[str, object]] = []
    datasets: dict[str, object] = {}
    selections: dict[str, dict[str, object]] = {}
    selected_epochs: dict[str, int] = {}
    for dataset in ("dblp", "uspto"):
        rows, metadata = load_dataset(input_dir, dataset)
        selection_path = (
            selection_dir / SELECTION_SUBDIRS[dataset] / "selection.json"
        )
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected_epoch = int(selection["best_epoch"])
        projected_config_path = (
            input_dir / dataset / "node_union_projected/run_config.json"
        )
        projected_config = json.loads(
            projected_config_path.read_text(encoding="utf-8")
        )
        checkpoint_name = Path(str(projected_config["checkpoint"])).name
        expected_name = f"checkpoint_epoch_{selected_epoch:04d}.pt"
        if checkpoint_name != expected_name:
            raise ValueError(
                f"{dataset}: projected test result uses {checkpoint_name}, "
                f"but validation selected {expected_name}"
            )
        selection["selection_json"] = str(selection_path)
        selection["test_projection_checkpoint"] = str(
            projected_config["checkpoint"]
        )
        selections[dataset] = selection
        selected_epochs[dataset] = selected_epoch
        metadata["selection_json"] = str(selection_path)
        metadata["selected_epoch"] = selected_epoch
        metadata["test_projection_checkpoint"] = str(
            projected_config["checkpoint"]
        )
        comparison_rows.extend(rows)
        datasets[dataset] = metadata

    table_path = out_dir / "topm_same_budget_recall_test500.tsv"
    write_tsv(table_path, comparison_rows)
    png_path, pdf_path = plot(comparison_rows, out_dir, selected_epochs)
    manifest = {
        "title": "Budget-matched Top-M candidate recall on formal 500-task test sets",
        "role_model": "gpt-5-mini",
        "embedding_model": "text-embedding-3-small",
        "space": (
            "raw normalized 1536-dimensional embedding space and independently "
            "validation-selected Stage-1-projected spaces"
        ),
        "checkpoint_selection_protocol": (
            "Each dataset independently selects one epoch on its 2018 validation "
            "holdout by mean pooled exact-member micro recall over M={1,3,5,10}; "
            "ties choose the earliest epoch. The 2019 formal test set is not used "
            "for checkpoint selection."
        ),
        "selections": selections,
        "multi_node_protocol": (
            "GPT-5 mini grounded-ancestor-owned minimal-tree role queries; "
            "max-weighted expert-node history aggregation; deduplicated per-node Top-M union"
        ),
        "matched_baseline_protocol": (
            "For every task and M, raw-text and raw-root retrieval use B_i equal "
            "to that task's raw deduplicated multi-node candidate count. Projected-root "
            "retrieval uses the corresponding projected multi-node candidate count."
        ),
        "metric": "pooled exact-member micro recall",
        "m_grid": [1, 3, 5, 10, 20, 50],
        "datasets": datasets,
        "comparison_tsv": str(table_path),
        "png": str(png_path),
        "pdf": str(pdf_path),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
