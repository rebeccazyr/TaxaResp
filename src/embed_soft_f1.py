from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np


def dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        item = str(value)
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def load_gold_teams(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    paper_order: list[str] = []
    teams: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or row.get("id") or "")
            gold = dedupe(row.get("team_author_ids") or [])
            if not paper_id or not gold:
                continue
            if paper_id in teams:
                raise ValueError(f"Duplicate task id in {path}: {paper_id}")
            paper_order.append(paper_id)
            teams[paper_id] = gold
    return paper_order, teams


def build_expert_mean_embeddings(
    author_papers_tsv: Path,
    history_ids_tsv: Path,
    history_embeddings_npy: Path,
    needed_experts: Iterable[str],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    history_ids: list[str] = []
    with history_ids_tsv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            history_ids.append(str(row["id"]))
    paper_to_row = {paper_id: idx for idx, paper_id in enumerate(history_ids)}

    embeddings = np.load(history_embeddings_npy, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(history_ids):
        raise ValueError(
            f"Embedding/id shape mismatch: embeddings={embeddings.shape}, ids={len(history_ids)}"
        )

    wanted = {str(expert_id) for expert_id in needed_experts}
    expert_rows: dict[str, list[int]] = {}
    missing_history_links = 0
    history_links = 0
    with author_papers_tsv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            expert_id = str(row.get("author_id") or "")
            if expert_id not in wanted:
                continue
            history_links += 1
            paper_id = str(row.get("history_paper_id") or "")
            embedding_row = paper_to_row.get(paper_id)
            if embedding_row is None:
                missing_history_links += 1
                continue
            expert_rows.setdefault(expert_id, []).append(embedding_row)

    expert_vectors: dict[str, np.ndarray] = {}
    zero_mean_experts = 0
    for expert_id in sorted(wanted):
        rows = sorted(set(expert_rows.get(expert_id, [])))
        if not rows:
            continue
        vector = np.asarray(embeddings[rows], dtype=np.float32).mean(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12 or not np.isfinite(norm):
            zero_mean_experts += 1
            continue
        expert_vectors[expert_id] = vector / norm

    return expert_vectors, {
        "embedding_rows": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "needed_experts": len(wanted),
        "experts_with_vectors": len(expert_vectors),
        "experts_without_vectors": len(wanted - set(expert_vectors)),
        "history_links": history_links,
        "missing_history_links": missing_history_links,
        "zero_mean_experts": zero_mean_experts,
    }


def maximum_bipartite_pairs(
    predictions: Sequence[str],
    gold: Sequence[str],
    is_match: Callable[[str, str], bool],
) -> list[tuple[str, str]]:
    preds = dedupe(predictions)
    golds = dedupe(gold)
    prediction_to_gold: dict[int, int] = {}

    def assign(gold_idx: int, seen_predictions: set[int]) -> bool:
        for prediction_idx, prediction in enumerate(preds):
            if prediction_idx in seen_predictions:
                continue
            if not is_match(prediction, golds[gold_idx]):
                continue
            seen_predictions.add(prediction_idx)
            previous_gold_idx = prediction_to_gold.get(prediction_idx)
            if previous_gold_idx is None or assign(previous_gold_idx, seen_predictions):
                prediction_to_gold[prediction_idx] = gold_idx
                return True
        return False

    for gold_idx in range(len(golds)):
        assign(gold_idx, set())
    return [
        (preds[prediction_idx], golds[gold_idx])
        for prediction_idx, gold_idx in sorted(prediction_to_gold.items())
    ]


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def f1_score(precision: float, recall: float) -> float:
    return safe_div(2.0 * precision * recall, precision + recall)


def evaluate_task(
    predictions: Sequence[str],
    gold: Sequence[str],
    expert_vectors: Mapping[str, np.ndarray],
    distance_threshold: float,
) -> dict[str, object]:
    preds = dedupe(predictions)
    golds = dedupe(gold)

    exact_pairs = maximum_bipartite_pairs(preds, golds, lambda pred, target: pred == target)

    def embedding_match(prediction: str, target: str) -> bool:
        if prediction == target:
            return True
        prediction_vector = expert_vectors.get(prediction)
        target_vector = expert_vectors.get(target)
        if prediction_vector is None or target_vector is None:
            return False
        distance = 1.0 - float(np.dot(prediction_vector, target_vector))
        return distance <= distance_threshold + 1e-12

    soft_pairs = maximum_bipartite_pairs(preds, golds, embedding_match)
    if len(soft_pairs) < len(exact_pairs):
        raise AssertionError("Embedding-soft hits cannot be lower than exact hits")

    predicted_count = len(preds)
    gold_count = len(golds)
    exact_hits = len(exact_pairs)
    soft_hits = len(soft_pairs)
    exact_precision = safe_div(exact_hits, predicted_count)
    exact_recall = safe_div(exact_hits, gold_count)
    soft_precision = safe_div(soft_hits, predicted_count)
    soft_recall = safe_div(soft_hits, gold_count)
    missing_prediction_ids = [expert_id for expert_id in preds if expert_id not in expert_vectors]
    missing_gold_ids = [expert_id for expert_id in golds if expert_id not in expert_vectors]

    return {
        "predicted_count": predicted_count,
        "gold_count": gold_count,
        "exact_hits": exact_hits,
        "exact_precision": exact_precision,
        "exact_recall": exact_recall,
        "exact_f1": f1_score(exact_precision, exact_recall),
        "embed_soft_hits": soft_hits,
        "embed_soft_precision": soft_precision,
        "embed_soft_recall": soft_recall,
        "embed_soft_f1": f1_score(soft_precision, soft_recall),
        "exact_matched_pairs": "|".join(f"{prediction}:{target}" for prediction, target in exact_pairs),
        "embed_soft_matched_pairs": "|".join(
            f"{prediction}:{target}" for prediction, target in soft_pairs
        ),
        "missing_prediction_vector_count": len(missing_prediction_ids),
        "missing_prediction_vector_ids": "|".join(missing_prediction_ids),
        "missing_gold_vector_count": len(missing_gold_ids),
        "missing_gold_vector_ids": "|".join(missing_gold_ids),
    }


def summarize_task_metrics(task_rows: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    if not task_rows:
        raise ValueError("No task rows to summarize")

    total_predictions = sum(int(row["predicted_count"]) for row in task_rows)
    total_gold = sum(int(row["gold_count"]) for row in task_rows)
    total_exact_hits = sum(int(row["exact_hits"]) for row in task_rows)
    total_soft_hits = sum(int(row["embed_soft_hits"]) for row in task_rows)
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
        "total_embed_soft_hits": total_soft_hits,
        "macro_exact_precision": mean("exact_precision"),
        "macro_exact_recall": mean("exact_recall"),
        "macro_exact_f1": mean("exact_f1"),
        "micro_exact_precision": micro_exact_precision,
        "micro_exact_recall": micro_exact_recall,
        "micro_exact_f1": f1_score(micro_exact_precision, micro_exact_recall),
        "macro_embed_soft_precision": mean("embed_soft_precision"),
        "macro_embed_soft_recall": mean("embed_soft_recall"),
        "macro_embed_soft_f1": mean("embed_soft_f1"),
        "micro_embed_soft_precision": micro_soft_precision,
        "micro_embed_soft_recall": micro_soft_recall,
        "micro_embed_soft_f1": f1_score(micro_soft_precision, micro_soft_recall),
        "missing_prediction_vector_occurrences": sum(
            int(row["missing_prediction_vector_count"]) for row in task_rows
        ),
        "missing_gold_vector_occurrences": sum(
            int(row["missing_gold_vector_count"]) for row in task_rows
        ),
    }
