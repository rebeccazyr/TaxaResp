"""Reusable helpers for leakage-free temporal USPTO team datasets.

The KDD experiments treat a patent as a task, inventors as the gold expert
team, CPC groups as task nodes, and an inventor's earlier utility patents as
history.  This module contains the domain-independent pieces used by the
USPTO dataset entrypoint: Jensen-Shannon divergence, stratified sampling, and
compact output/statistics helpers.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, Mapping, Sequence


def team_size_bucket(team_size: int) -> str:
    """Return the same team-size buckets used by the canonical DBLP splits."""

    return "8+" if team_size >= 8 else str(team_size)


def jensen_shannon_divergence(
    left: Mapping[str, float], right: Mapping[str, float]
) -> float | None:
    """Natural-log Jensen-Shannon divergence for two nonnegative profiles.

    ``None`` is returned when either side is empty, matching the DBLP feature
    implementation used to select the role-aware training pool.
    """

    left_total = float(sum(left.values()))
    right_total = float(sum(right.values()))
    if left_total <= 0.0 or right_total <= 0.0:
        return None
    value = 0.0
    for key in set(left) | set(right):
        p = float(left.get(key, 0.0)) / left_total
        q = float(right.get(key, 0.0)) / right_total
        midpoint = 0.5 * (p + q)
        if p > 0.0:
            value += 0.5 * p * math.log(p / midpoint)
        if q > 0.0:
            value += 0.5 * q * math.log(q / midpoint)
    return value


def pairwise_jsd_stats(
    member_ids: Iterable[str], profiles: Mapping[str, Mapping[str, float]]
) -> tuple[float, float, int]:
    """Return mean, minimum, and valid-pair count across unique members."""

    values: list[float] = []
    for left, right in combinations(sorted(set(member_ids)), 2):
        value = jensen_shannon_divergence(
            profiles.get(left, {}), profiles.get(right, {})
        )
        if value is not None:
            values.append(value)
    if not values:
        return 0.0, 0.0, 0
    return sum(values) / len(values), min(values), len(values)


def largest_remainder_quotas(counts: Counter[str], size: int) -> dict[str, int]:
    """Allocate an exact sample size proportionally across team-size buckets."""

    total = sum(counts.values())
    if size < 0:
        raise ValueError("sample size must be nonnegative")
    if size > total:
        raise ValueError(f"requested {size} rows from a pool of {total}")
    if size == 0:
        return {bucket: 0 for bucket in counts}
    exact = {bucket: size * count / total for bucket, count in counts.items()}
    quotas = {bucket: int(value) for bucket, value in exact.items()}
    remainder = size - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda bucket: (
            exact[bucket] - quotas[bucket],
            counts[bucket],
            bucket,
        ),
        reverse=True,
    )
    for bucket in order[:remainder]:
        quotas[bucket] += 1
    return quotas


def stratified_partition(
    rows: Sequence[dict], sizes: Sequence[int], seed: int
) -> list[list[dict]]:
    """Draw disjoint, reproducible partitions stratified by team-size bucket."""

    if sum(sizes) > len(rows):
        raise ValueError(
            f"requested {sum(sizes)} total rows from a pool of {len(rows)}"
        )
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        bucket = str(row.get("team_size_bucket") or team_size_bucket(row["team_size"]))
        by_bucket[bucket].append(row)
    for bucket_rows in by_bucket.values():
        rng.shuffle(bucket_rows)

    partitions: list[list[dict]] = []
    remaining_counts = Counter(
        {bucket: len(bucket_rows) for bucket, bucket_rows in by_bucket.items()}
    )
    for size in sizes:
        quotas = largest_remainder_quotas(remaining_counts, size)
        selected: list[dict] = []
        for bucket in sorted(quotas):
            take = quotas[bucket]
            selected.extend(by_bucket[bucket][:take])
            del by_bucket[bucket][:take]
            remaining_counts[bucket] -= take
        rng.shuffle(selected)
        partitions.append(selected)
    return partitions


def summary_row(split: str, rows: Sequence[dict]) -> dict[str, object]:
    """Build the table statistics shown for the canonical DBLP datasets."""

    expert_ids = {
        str(expert_id)
        for row in rows
        for expert_id in row.get("team_inventor_ids", row.get("team_author_ids", []))
    }
    appearances = sum(int(row["team_size"]) for row in rows)
    distribution = Counter(
        str(row.get("team_size_bucket") or team_size_bucket(int(row["team_size"])))
        for row in rows
    )
    return {
        "split": split,
        "task_year": (
            str(next(iter({int(row["year"]) for row in rows}))) if rows else ""
        ),
        "history_cutoff": (
            f"year < {next(iter({int(row['history_cutoff_year']) for row in rows}))}"
            if rows
            else ""
        ),
        "patents": len(rows),
        "inventor_appearances": appearances,
        "unique_inventors": len(expert_ids),
        "mean_team_size": f"{(appearances / len(rows)) if rows else 0.0:.6f}",
        "team_size_distribution": json.dumps(
            dict(sorted(distribution.items())), sort_keys=True
        ),
    }

