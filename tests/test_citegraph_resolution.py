from __future__ import annotations

from src.citegraph_resolution import (
    aggregate_resolution_runs,
    select_best_resolution,
)


def run_row(resolution: float, seed: int, separation: float) -> dict:
    return {
        "resolution": f"{resolution:.6f}",
        "seed": seed,
        "author_nodes": 100,
        "undirected_edges": 200,
        "isolated_authors": 5,
        "validation_tasks": 10,
        "validation_tasks_with_2plus_authors": 10,
        "gold_author_pairs": 30,
        "separation_score": separation,
        "gold_pair_same_block_rate": 0.4,
        "random_pair_same_block_rate": 0.1,
        "gold_vs_random_lift": 4.0,
        "blocks": 10,
        "largest_block_authors": 20,
        "singleton_blocks": 5,
        "all_authors_same_block_task_rate": 0.2,
        "mean_distinct_blocks_per_team": 2.0,
        "louvain_modularity_at_resolution": 0.5,
        "standard_modularity_gamma1": 0.45,
    }


def test_resolution_selection_averages_seeds() -> None:
    rows = [
        run_row(1.0, 13, 0.20),
        run_row(1.0, 21, 0.40),
        run_row(2.0, 13, 0.31),
        run_row(2.0, 21, 0.31),
    ]

    summary = aggregate_resolution_runs(rows, [1.0, 2.0], [13, 21])
    best = select_best_resolution(
        summary,
        metric="separation_score",
        tie_tolerance=0.0,
    )

    assert float(summary[0]["mean_separation_score"]) == 0.3
    assert float(summary[0]["std_separation_score"]) == 0.1
    assert float(best["resolution"]) == 2.0


def test_near_tie_selects_more_conservative_larger_resolution() -> None:
    rows = [
        run_row(1.0, 13, 0.30000),
        run_row(2.0, 13, 0.29995),
    ]
    summary = aggregate_resolution_runs(rows, [1.0, 2.0], [13])

    best = select_best_resolution(
        summary,
        metric="separation_score",
        tie_tolerance=0.0001,
    )

    assert float(best["resolution"]) == 2.0


def test_selection_applies_random_pair_and_modularity_guardrails() -> None:
    rows = [
        run_row(0.5, 13, 0.50),
        run_row(1.0, 13, 0.20),
        run_row(2.0, 13, 0.10),
        run_row(5.0, 13, 0.30),
    ]
    rows[0]["random_pair_same_block_rate"] = 0.20
    rows[1]["random_pair_same_block_rate"] = 0.08
    rows[2]["random_pair_same_block_rate"] = 0.04
    rows[3]["random_pair_same_block_rate"] = 0.01
    rows[0]["standard_modularity_gamma1"] = 0.70
    rows[1]["standard_modularity_gamma1"] = 0.69
    rows[2]["standard_modularity_gamma1"] = 0.68
    rows[3]["standard_modularity_gamma1"] = 0.50
    summary = aggregate_resolution_runs(
        rows,
        [0.5, 1.0, 2.0, 5.0],
        [13],
    )

    best = select_best_resolution(
        summary,
        metric="separation_score",
        tie_tolerance=0.0,
        max_random_pair_rate=0.05,
        min_standard_modularity_ratio=0.95,
    )

    assert float(best["resolution"]) == 2.0
