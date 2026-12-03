from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.embed_soft_f1 import (
    dedupe,
    f1_score,
    maximum_bipartite_pairs,
    safe_div,
)


def load_membership(path: Path) -> dict[str, str]:
    membership: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"author_id", "block_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            expert_id = str(row.get("author_id") or "").strip()
            block_id = str(row.get("block_id") or "").strip()
            if not expert_id or not block_id:
                continue
            if expert_id in membership:
                raise ValueError(f"duplicate expert in membership {path}: {expert_id}")
            membership[expert_id] = block_id
    return membership


def evaluate_task(
    predictions: Sequence[str],
    gold: Sequence[str],
    expert_to_block: Mapping[str, str],
) -> dict[str, object]:
    preds = dedupe(predictions)
    golds = dedupe(gold)
    exact_pairs = maximum_bipartite_pairs(
        preds,
        golds,
        lambda prediction, target: prediction == target,
    )

    def citegraph_match(prediction: str, target: str) -> bool:
        if prediction == target:
            return True
        prediction_block = expert_to_block.get(prediction)
        target_block = expert_to_block.get(target)
        return (
            prediction_block is not None
            and target_block is not None
            and prediction_block == target_block
        )

    soft_pairs = maximum_bipartite_pairs(preds, golds, citegraph_match)
    if len(soft_pairs) < len(exact_pairs):
        raise AssertionError("CiteGraph-soft hits cannot be lower than exact hits")

    predicted_count = len(preds)
    gold_count = len(golds)
    exact_hits = len(exact_pairs)
    soft_hits = len(soft_pairs)
    exact_precision = safe_div(exact_hits, predicted_count)
    exact_recall = safe_div(exact_hits, gold_count)
    soft_precision = safe_div(soft_hits, predicted_count)
    soft_recall = safe_div(soft_hits, gold_count)
    missing_prediction_ids = [
        expert_id for expert_id in preds if expert_id not in expert_to_block
    ]
    missing_gold_ids = [
        expert_id for expert_id in golds if expert_id not in expert_to_block
    ]
    return {
        "predicted_count": predicted_count,
        "gold_count": gold_count,
        "exact_hits": exact_hits,
        "exact_precision": exact_precision,
        "exact_recall": exact_recall,
        "exact_f1": f1_score(exact_precision, exact_recall),
        "citegraph_soft_hits": soft_hits,
        "citegraph_soft_precision": soft_precision,
        "citegraph_soft_recall": soft_recall,
        "citegraph_soft_f1": f1_score(soft_precision, soft_recall),
        "exact_matched_pairs": "|".join(
            f"{prediction}:{target}" for prediction, target in exact_pairs
        ),
        "citegraph_soft_matched_pairs": "|".join(
            f"{prediction}:{target}" for prediction, target in soft_pairs
        ),
        "missing_prediction_block_count": len(missing_prediction_ids),
        "missing_prediction_block_ids": "|".join(missing_prediction_ids),
        "missing_gold_block_count": len(missing_gold_ids),
        "missing_gold_block_ids": "|".join(missing_gold_ids),
    }


def summarize_task_metrics(
    task_rows: Sequence[Mapping[str, object]],
) -> dict[str, float | int]:
    if not task_rows:
        raise ValueError("No task rows to summarize")

    total_predictions = sum(int(row["predicted_count"]) for row in task_rows)
    total_gold = sum(int(row["gold_count"]) for row in task_rows)
    total_exact_hits = sum(int(row["exact_hits"]) for row in task_rows)
    total_soft_hits = sum(int(row["citegraph_soft_hits"]) for row in task_rows)
    micro_exact_precision = safe_div(total_exact_hits, total_predictions)
    micro_exact_recall = safe_div(total_exact_hits, total_gold)
    micro_soft_precision = safe_div(total_soft_hits, total_predictions)
    micro_soft_recall = safe_div(total_soft_hits, total_gold)

    def mean(field: str) -> float:
        return float(np.mean([float(row[field]) for row in task_rows]))

    return {
        "tasks": len(task_rows),
        "tasks_with_predictions": sum(
            int(int(row["predicted_count"]) > 0) for row in task_rows
        ),
        "empty_prediction_tasks": sum(
            int(int(row["predicted_count"]) == 0) for row in task_rows
        ),
        "total_predictions": total_predictions,
        "total_gold": total_gold,
        "total_exact_hits": total_exact_hits,
        "total_citegraph_soft_hits": total_soft_hits,
        "macro_exact_precision": mean("exact_precision"),
        "macro_exact_recall": mean("exact_recall"),
        "macro_exact_f1": mean("exact_f1"),
        "micro_exact_precision": micro_exact_precision,
        "micro_exact_recall": micro_exact_recall,
        "micro_exact_f1": f1_score(micro_exact_precision, micro_exact_recall),
        "macro_citegraph_soft_precision": mean("citegraph_soft_precision"),
        "macro_citegraph_soft_recall": mean("citegraph_soft_recall"),
        "macro_citegraph_soft_f1": mean("citegraph_soft_f1"),
        "micro_citegraph_soft_precision": micro_soft_precision,
        "micro_citegraph_soft_recall": micro_soft_recall,
        "micro_citegraph_soft_f1": f1_score(
            micro_soft_precision,
            micro_soft_recall,
        ),
        "missing_prediction_block_occurrences": sum(
            int(row["missing_prediction_block_count"]) for row in task_rows
        ),
        "missing_gold_block_occurrences": sum(
            int(row["missing_gold_block_count"]) for row in task_rows
        ),
    }
