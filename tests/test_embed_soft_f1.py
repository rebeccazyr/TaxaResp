from __future__ import annotations

import numpy as np

from src.embed_soft_f1 import evaluate_task, summarize_task_metrics


def test_embedding_soft_matching_is_one_to_one_and_deduplicates_predictions() -> None:
    vectors = {
        "p": np.asarray([1.0, 0.0], dtype=np.float32),
        "g1": np.asarray([1.0, 0.0], dtype=np.float32),
        "g2": np.asarray([1.0, 0.0], dtype=np.float32),
    }
    row = evaluate_task(["p", "p"], ["g1", "g2"], vectors, distance_threshold=0.01)

    assert row["predicted_count"] == 1
    assert row["gold_count"] == 2
    assert row["exact_hits"] == 0
    assert row["embed_soft_hits"] == 1
    assert row["embed_soft_f1"] == 2.0 / 3.0


def test_exact_match_remains_soft_match_without_prediction_vector() -> None:
    row = evaluate_task(["same"], ["same"], {}, distance_threshold=0.0)

    assert row["exact_hits"] == 1
    assert row["embed_soft_hits"] == 1
    assert row["embed_soft_f1"] == 1.0
    assert row["missing_prediction_vector_count"] == 1


def test_summary_uses_task_mean_for_macro_and_totals_for_micro() -> None:
    vectors = {
        "a": np.asarray([1.0, 0.0], dtype=np.float32),
        "b": np.asarray([0.0, 1.0], dtype=np.float32),
    }
    rows = [
        evaluate_task(["a"], ["a"], vectors, distance_threshold=0.0),
        evaluate_task([], ["b"], vectors, distance_threshold=0.0),
    ]
    summary = summarize_task_metrics(rows)

    assert summary["macro_embed_soft_f1"] == 0.5
    assert summary["micro_embed_soft_f1"] == 2.0 / 3.0
    assert summary["tasks"] == 2
    assert summary["empty_prediction_tasks"] == 1
