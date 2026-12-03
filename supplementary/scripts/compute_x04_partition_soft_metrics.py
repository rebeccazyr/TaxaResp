#!/usr/bin/env python3
"""Add Embed-Soft and CiteGraph-Soft F1 to X04 partition controls."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


HERE = Path(__file__).resolve().parents[2]
KDD_ROOT = HERE.parent / "expert_finding/OpeNTF/kdd"
HISTORY_ROOT = KDD_ROOT / (
    "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
    "highconf2_histge5"
)
DEFAULT_INPUT = HERE / (
    "outputs/x04_partition_end_to_end_gt_k/"
    "x04_partition_end_to_end_gt_k_per_task.tsv"
)
DEFAULT_MEMBERSHIP = KDD_ROOT / (
    "outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    parser.add_argument("--embed-distance-threshold", type=float, default=0.3065)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "outputs/x04_partition_end_to_end_gt_k/soft_metrics",
    )
    return parser.parse_args()


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if str(KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(KDD_ROOT))
    from src.citegraph_soft_f1 import evaluate_task as cite_evaluate_task
    from src.citegraph_soft_f1 import load_membership
    from src.embed_soft_f1 import build_expert_mean_embeddings
    from src.embed_soft_f1 import evaluate_task as embed_evaluate_task

    input_path = args.input.resolve()
    rows = read_tsv(input_path)
    if not rows:
        raise ValueError(f"No rows in {input_path}")

    grouped: dict[tuple[str, int], dict[str, tuple[list[str], list[str]]]] = (
        defaultdict(dict)
    )
    needed_experts: set[str] = set()
    gold_by_paper: dict[str, list[str]] = {}
    for row in rows:
        paper_id = str(row["paper_id"])
        method = str(row["method"])
        repeat = int(row["repeat"])
        predicted = dedupe(str(row["predicted_roster"]).split(","))
        gold = dedupe(str(row["gold_roster"]).split(","))
        previous_gold = gold_by_paper.setdefault(paper_id, gold)
        if set(previous_gold) != set(gold):
            raise ValueError(f"Gold roster mismatch for {paper_id}")
        key = (method, repeat)
        if paper_id in grouped[key]:
            raise ValueError(f"Duplicate {key} row for {paper_id}")
        grouped[key][paper_id] = (predicted, gold)
        needed_experts.update(predicted)
        needed_experts.update(gold)

    task_ids = sorted(gold_by_paper)
    for key, predictions in grouped.items():
        if set(predictions) != set(task_ids):
            raise ValueError(f"Task coverage mismatch for {key}")

    expert_vectors, vector_audit = build_expert_mean_embeddings(
        HISTORY_ROOT / "test_history_embedding_inputs/author_history_papers.tsv",
        HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embedding_ids.tsv",
        HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embeddings.npy",
        needed_experts,
    )
    membership = load_membership(args.membership.resolve())

    repeat_rows: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []
    for method, repeat in sorted(grouped):
        exact_values = []
        embed_values = []
        cite_values = []
        for paper_id in task_ids:
            predicted, gold = grouped[(method, repeat)][paper_id]
            embed = embed_evaluate_task(
                predicted,
                gold,
                expert_vectors,
                distance_threshold=args.embed_distance_threshold,
            )
            cite = cite_evaluate_task(predicted, gold, membership)
            exact = float(embed["exact_f1"])
            embed_soft = float(embed["embed_soft_f1"])
            cite_soft = float(cite["citegraph_soft_f1"])
            exact_values.append(exact)
            embed_values.append(embed_soft)
            cite_values.append(cite_soft)
            per_task_rows.append(
                {
                    "method": method,
                    "repeat": repeat,
                    "paper_id": paper_id,
                    "exact_f1_percent": 100.0 * exact,
                    "embed_soft_f1_percent": 100.0 * embed_soft,
                    "citegraph_soft_f1_percent": 100.0 * cite_soft,
                }
            )
        repeat_rows.append(
            {
                "method": method,
                "repeat": repeat,
                "tasks": len(task_ids),
                "exact_f1_percent": 100.0 * float(np.mean(exact_values)),
                "embed_soft_f1_percent": 100.0 * float(np.mean(embed_values)),
                "citegraph_soft_f1_percent": 100.0 * float(np.mean(cite_values)),
            }
        )

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        by_method[str(row["method"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for method, method_rows in by_method.items():
        summary: dict[str, Any] = {
            "method": method,
            "tasks": len(task_ids),
            "repeats": len(method_rows),
        }
        for metric in (
            "exact_f1_percent",
            "embed_soft_f1_percent",
            "citegraph_soft_f1_percent",
        ):
            values = np.asarray(
                [float(row[metric]) for row in method_rows], dtype=np.float64
            )
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )
        summary_rows.append(summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "summary.tsv", summary_rows)
    write_tsv(args.out_dir / "per_repeat.tsv", repeat_rows)
    write_tsv(args.out_dir / "per_task.tsv", per_task_rows)
    payload = {
        "input": str(input_path),
        "tasks": len(task_ids),
        "embed_distance_threshold": args.embed_distance_threshold,
        "membership": str(args.membership.resolve()),
        "vector_audit": vector_audit,
        "summary": summary_rows,
    }
    (args.out_dir / "run_config_and_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
