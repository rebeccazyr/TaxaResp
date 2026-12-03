from __future__ import annotations

from src.citegraph_soft_f1 import evaluate_task, summarize_task_metrics


def test_citegraph_matching_is_one_to_one_and_deduplicates_predictions() -> None:
    membership = {
        "p": "block-a",
        "g1": "block-a",
        "g2": "block-a",
    }

    row = evaluate_task(["p", "p"], ["g1", "g2"], membership)

    assert row["predicted_count"] == 1
    assert row["gold_count"] == 2
    assert row["exact_hits"] == 0
    assert row["citegraph_soft_hits"] == 1
    assert row["citegraph_soft_f1"] == 2.0 / 3.0


def test_exact_match_survives_missing_membership() -> None:
    row = evaluate_task(["same"], ["same"], {})

    assert row["exact_hits"] == 1
    assert row["citegraph_soft_hits"] == 1
    assert row["citegraph_soft_f1"] == 1.0
    assert row["missing_prediction_block_count"] == 1
    assert row["missing_gold_block_count"] == 1


def test_different_blocks_do_not_match() -> None:
    row = evaluate_task(
        ["prediction"],
        ["gold"],
        {"prediction": "one", "gold": "two"},
    )

    assert row["citegraph_soft_hits"] == 0
    assert row["citegraph_soft_f1"] == 0.0


def test_summary_uses_task_mean_for_macro_and_totals_for_micro() -> None:
    rows = [
        evaluate_task(["a"], ["a"], {}),
        evaluate_task([], ["b"], {}),
    ]

    summary = summarize_task_metrics(rows)

    assert summary["macro_citegraph_soft_f1"] == 0.5
    assert summary["micro_citegraph_soft_f1"] == 2.0 / 3.0
    assert summary["tasks"] == 2
    assert summary["empty_prediction_tasks"] == 1
