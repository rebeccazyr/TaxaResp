from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import mean, pstdev
from typing import Any


def aggregate_resolution_runs(
    run_rows: Sequence[dict[str, Any]],
    resolutions: Sequence[float],
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    by_resolution: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        by_resolution[float(row["resolution"])].append(row)

    mean_fields = (
        "separation_score",
        "gold_pair_same_block_rate",
        "random_pair_same_block_rate",
        "gold_vs_random_lift",
        "blocks",
        "largest_block_authors",
        "singleton_blocks",
        "all_authors_same_block_task_rate",
        "mean_distinct_blocks_per_team",
        "louvain_modularity_at_resolution",
        "standard_modularity_gamma1",
    )
    rows: list[dict[str, Any]] = []
    for resolution in resolutions:
        group = by_resolution[float(resolution)]
        if len(group) != len(seeds):
            raise ValueError(
                f"resolution {resolution:g} has {len(group)} runs; "
                f"expected {len(seeds)}"
            )
        row: dict[str, Any] = {
            "resolution": f"{resolution:.6f}",
            "seeds": ",".join(str(seed) for seed in seeds),
            "runs": len(group),
            "author_nodes": group[0]["author_nodes"],
            "undirected_edges": group[0]["undirected_edges"],
            "isolated_authors": group[0]["isolated_authors"],
            "validation_tasks": group[0]["validation_tasks"],
            "validation_tasks_with_2plus_authors": group[0][
                "validation_tasks_with_2plus_authors"
            ],
            "gold_author_pairs": group[0]["gold_author_pairs"],
        }
        for field in mean_fields:
            values = [float(item[field]) for item in group]
            row[f"mean_{field}"] = f"{mean(values):.12f}"
            row[f"std_{field}"] = f"{pstdev(values):.12f}"
        rows.append(row)
    return rows


def select_best_resolution(
    rows: Sequence[dict[str, Any]],
    metric: str,
    tie_tolerance: float,
    *,
    max_random_pair_rate: float | None = None,
    min_standard_modularity_ratio: float | None = None,
) -> dict[str, Any]:
    mean_metric = f"mean_{metric}"
    eligible = list(rows)
    if max_random_pair_rate is not None:
        eligible = [
            row
            for row in eligible
            if float(row["mean_random_pair_same_block_rate"])
            <= max_random_pair_rate + 1e-12
        ]
    if min_standard_modularity_ratio is not None:
        if not 0.0 <= min_standard_modularity_ratio <= 1.0:
            raise ValueError(
                "min_standard_modularity_ratio must be between 0 and 1"
            )
        max_modularity = max(
            float(row["mean_standard_modularity_gamma1"]) for row in rows
        )
        modularity_floor = min_standard_modularity_ratio * max_modularity
        eligible = [
            row
            for row in eligible
            if float(row["mean_standard_modularity_gamma1"])
            >= modularity_floor - 1e-12
        ]
    if not eligible:
        raise ValueError(
            "no resolution satisfies the random-pair/modularity guardrails"
        )

    best: dict[str, Any] | None = None
    best_score = float("-inf")
    for row in eligible:
        score = float(row[mean_metric])
        resolution = float(row["resolution"])
        if (
            best is None
            or score > best_score + tie_tolerance
            or (
                abs(score - best_score) <= tie_tolerance
                and resolution > float(best["resolution"])
            )
        ):
            best = row
            best_score = score
    if best is None:
        raise ValueError("no resolution rows to select from")
    return best
