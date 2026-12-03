#!/usr/bin/env python3
"""Compute leakage-controlled cross-fitted vBnn size calibrations on DBLP.

The available CIKM22/vBnn artifact contains ranked scores for the 500 formal
2019 tasks only.  This script therefore uses deterministic five-fold
cross-fitting: each task is evaluated with a Top-K or score threshold selected
only from the other folds.  It is a diagnostic fallback, not a replacement for
selection on an external 2018 vBnn validation-ranking artifact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


HERE = Path(__file__).resolve().parents[2]
KDD_ROOT = HERE
DEFAULT_PREDICTIONS = HERE / "results/baselines/CIKM22-1-predictions.jsonl"
DEFAULT_TASKS = KDD_ROOT / (
    "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
    "highconf2_histge5/test_500.jsonl"
)
DEFAULT_HISTORY_ROOT = KDD_ROOT / (
    "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
    "highconf2_histge5"
)
DEFAULT_MEMBERSHIP = KDD_ROOT / (
    "outputs/citegraph/dblp_test2019_louvain_r1p5/best_membership.tsv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--embed-distance-threshold", type=float, default=0.3065)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "outputs/x06_vbnn_crossfit_calibration",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def fold_of(paper_id: str, folds: int) -> int:
    digest = hashlib.sha256(paper_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % folds


def task_exact_f1(predictions: Sequence[str], gold: Sequence[str]) -> float:
    predicted = set(dedupe(predictions))
    target = set(dedupe(gold))
    hits = len(predicted & target)
    return 2.0 * hits / (len(predicted) + len(target)) if predicted or target else 0.0


def select_top_k(rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> tuple[int, float, float]:
    best: tuple[tuple[float, float, int], int, float, float] | None = None
    max_k = max(len(rows[index]["predicted_author_ids"]) for index in indices)
    for k in range(1, max_k + 1):
        f1 = float(
            np.mean(
                [
                    task_exact_f1(
                        rows[index]["predicted_author_ids"][:k],
                        rows[index]["ground_truth_author_ids"],
                    )
                    for index in indices
                ]
            )
        )
        mae = float(
            np.mean(
                [
                    abs(
                        k
                        - len(dedupe(rows[index]["ground_truth_author_ids"]))
                    )
                    for index in indices
                ]
            )
        )
        key = (f1, -mae, -k)
        if best is None or key > best[0]:
            best = (key, k, f1, mae)
    if best is None:
        raise ValueError("No Top-K candidate")
    return best[1], best[2], best[3]


def select_threshold(
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> tuple[float, float, float, float]:
    gold_sizes = np.asarray(
        [len(dedupe(rows[index]["ground_truth_author_ids"])) for index in indices],
        dtype=np.int64,
    )
    events: list[tuple[float, int, int]] = []
    for local_index, row_index in enumerate(indices):
        row = rows[row_index]
        gold = set(dedupe(row["ground_truth_author_ids"]))
        for expert_id, score in zip(row["predicted_author_ids"], row["scores"]):
            events.append((float(score), local_index, int(str(expert_id) in gold)))
    events.sort(reverse=True)
    sizes = np.zeros(len(indices), dtype=np.int64)
    hits = np.zeros(len(indices), dtype=np.int64)
    best: tuple[tuple[float, float, float, float], float, float, float, float] | None = None
    cursor = 0
    while cursor < len(events):
        threshold = events[cursor][0]
        end = cursor
        while end < len(events) and events[end][0] == threshold:
            _, local_index, hit = events[end]
            sizes[local_index] += 1
            hits[local_index] += hit
            end += 1
        f1 = float(np.mean(2.0 * hits / (sizes + gold_sizes)))
        mae = float(np.mean(np.abs(sizes - gold_sizes)))
        mean_size = float(np.mean(sizes))
        key = (f1, -mae, -mean_size, threshold)
        if best is None or key > best[0]:
            best = (key, threshold, f1, mae, mean_size)
        cursor = end
    if best is None:
        raise ValueError("No threshold candidate")
    return best[1], best[2], best[3], best[4]


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise SystemExit("--folds must be at least 2")
    if str(KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(KDD_ROOT))
    from src.citegraph_soft_f1 import evaluate_task as cite_evaluate_task
    from src.citegraph_soft_f1 import load_membership
    from src.embed_soft_f1 import build_expert_mean_embeddings
    from src.embed_soft_f1 import evaluate_task as embed_evaluate_task
    from src.embed_soft_f1 import load_gold_teams

    rows = read_jsonl(args.predictions)
    paper_order, canonical_gold = load_gold_teams(args.tasks)
    row_by_paper = {str(row["paper_id"]): row for row in rows}
    if set(row_by_paper) != set(paper_order):
        raise ValueError("vBnn predictions do not exactly cover the canonical tasks")
    for paper_id in paper_order:
        if set(dedupe(row_by_paper[paper_id]["ground_truth_author_ids"])) != set(
            canonical_gold[paper_id]
        ):
            raise ValueError(f"Gold-team mismatch for {paper_id}")
    ordered_rows = [row_by_paper[paper_id] for paper_id in paper_order]
    folds = np.asarray(
        [fold_of(paper_id, args.folds) for paper_id in paper_order],
        dtype=np.int64,
    )

    predictions: dict[str, dict[str, list[str]]] = {
        "vBnn Crossfit Val-Selected Top-K": {},
        "vBnn Crossfit Cal-Threshold": {},
    }
    selection_rows: list[dict[str, Any]] = []
    for fold in range(args.folds):
        train_indices = [index for index in range(len(rows)) if folds[index] != fold]
        test_indices = [index for index in range(len(rows)) if folds[index] == fold]
        k, k_f1, k_mae = select_top_k(ordered_rows, train_indices)
        threshold, threshold_f1, threshold_mae, threshold_size = select_threshold(
            ordered_rows, train_indices
        )
        selection_rows.append(
            {
                "fold": fold,
                "calibration_tasks": len(train_indices),
                "heldout_tasks": len(test_indices),
                "selected_k": k,
                "calibration_topk_exact_f1_percent": 100.0 * k_f1,
                "calibration_topk_size_mae": k_mae,
                "selected_threshold": threshold,
                "calibration_threshold_exact_f1_percent": 100.0 * threshold_f1,
                "calibration_threshold_size_mae": threshold_mae,
                "calibration_threshold_mean_size": threshold_size,
            }
        )
        for index in test_indices:
            row = ordered_rows[index]
            paper_id = paper_order[index]
            predictions["vBnn Crossfit Val-Selected Top-K"][paper_id] = dedupe(
                row["predicted_author_ids"][:k]
            )
            predictions["vBnn Crossfit Cal-Threshold"][paper_id] = dedupe(
                expert_id
                for expert_id, score in zip(
                    row["predicted_author_ids"], row["scores"]
                )
                if float(score) >= threshold
            )

    needed_experts = {
        expert_id
        for gold in canonical_gold.values()
        for expert_id in gold
    }
    for method_predictions in predictions.values():
        needed_experts.update(
            expert_id
            for roster in method_predictions.values()
            for expert_id in roster
        )
    expert_vectors, vector_audit = build_expert_mean_embeddings(
        DEFAULT_HISTORY_ROOT / "test_history_embedding_inputs/author_history_papers.tsv",
        DEFAULT_HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embedding_ids.tsv",
        DEFAULT_HISTORY_ROOT
        / "test_history_embeddings_openai/history_paper_embeddings.npy",
        needed_experts,
    )
    membership = load_membership(args.membership)

    summary_rows: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for method, method_predictions in predictions.items():
        sizes: list[int] = []
        size_errors: list[int] = []
        exact_f1_values: list[float] = []
        embed_f1_values: list[float] = []
        cite_f1_values: list[float] = []
        for paper_id in paper_order:
            roster = method_predictions[paper_id]
            gold = canonical_gold[paper_id]
            embed = embed_evaluate_task(
                roster,
                gold,
                expert_vectors,
                distance_threshold=args.embed_distance_threshold,
            )
            cite = cite_evaluate_task(roster, gold, membership)
            sizes.append(len(roster))
            size_errors.append(abs(len(roster) - len(gold)))
            exact_f1_values.append(float(embed["exact_f1"]))
            embed_f1_values.append(float(embed["embed_soft_f1"]))
            cite_f1_values.append(float(cite["citegraph_soft_f1"]))
            per_task_rows.append(
                {
                    "method": method,
                    "paper_id": paper_id,
                    "fold": int(folds[paper_order.index(paper_id)]),
                    "predicted_size": len(roster),
                    "gold_size": len(gold),
                    "size_error": abs(len(roster) - len(gold)),
                    "exact_f1_percent": 100.0 * float(embed["exact_f1"]),
                    "embed_soft_f1_percent": 100.0
                    * float(embed["embed_soft_f1"]),
                    "citegraph_soft_f1_percent": 100.0
                    * float(cite["citegraph_soft_f1"]),
                    "predicted_author_ids": ",".join(roster),
                    "gold_author_ids": ",".join(gold),
                }
            )
            prediction_rows.append(
                {
                    "method": method,
                    "paper_id": paper_id,
                    "ground_truth_author_ids": gold,
                    "predicted_author_ids": roster,
                }
            )
        summary_rows.append(
            {
                "method": method,
                "tasks": len(paper_order),
                "mean_predicted_size": float(np.mean(sizes)),
                "exact_f1_percent": 100.0 * float(np.mean(exact_f1_values)),
                "embed_soft_f1_percent": 100.0 * float(np.mean(embed_f1_values)),
                "citegraph_soft_f1_percent": 100.0 * float(np.mean(cite_f1_values)),
                "size_mae": float(np.mean(size_errors)),
                "empty_prediction_tasks": int(sum(size == 0 for size in sizes)),
                "max_predicted_size": int(max(sizes)),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "x06_vbnn_crossfit_summary.tsv", summary_rows)
    write_tsv(args.out_dir / "x06_vbnn_crossfit_selected_parameters.tsv", selection_rows)
    write_tsv(args.out_dir / "x06_vbnn_crossfit_per_task.tsv", per_task_rows)
    write_jsonl(args.out_dir / "x06_vbnn_crossfit_predictions.jsonl", prediction_rows)
    run_config = {
        "protocol": (
            "deterministic five-fold cross-fitting over the formal 500-task set; "
            "every task is evaluated with a parameter selected without its label"
        ),
        "limitation": (
            "external 2018 vBnn validation rankings were unavailable; replace "
            "cross-fitting with external validation selection for the final paper"
        ),
        "selection_metric": (
            "macro Exact F1; ties broken by lower Size MAE, then smaller roster"
        ),
        "fold_hash": "sha256(paper_id) first 8 bytes modulo folds",
        "folds": args.folds,
        "embedding_distance_threshold": args.embed_distance_threshold,
        "citegraph_membership": str(args.membership),
        "prediction_source": str(args.predictions),
        "tasks": str(args.tasks),
        "vector_audit": vector_audit,
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary_rows, "selection": selection_rows}, indent=2))
    print(f"out_dir={args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
