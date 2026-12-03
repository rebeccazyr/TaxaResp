#!/usr/bin/env python3
"""Audit frozen soft-match null rates on the two 10K candidate pools."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "outputs/candidate_pool_experiment"
KDD_ROOT = REPO_ROOT
TASKS = (
    KDD_ROOT
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/"
    "test_500.jsonl"
)
POOLS = {
    "pre2019_sampled_10k": ROOT / "pre2019_sampled_10k/candidate_pool.tsv",
    "gt_covered_matched_10k": ROOT / "gt_covered_matched_10k/candidate_pool.tsv",
}


def read_column(path: Path, column: str) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [str(row[column]) for row in csv.DictReader(handle, delimiter="\t")]


def sampled_embedding_rate(
    left: np.ndarray,
    right: np.ndarray,
    *,
    samples: int,
    threshold_cosine: float,
    rng: np.random.Generator,
    exclude_same_index: bool,
    chunk_size: int = 10_000,
) -> tuple[float, float, float]:
    hits = 0
    completed = 0
    while completed < samples:
        size = min(chunk_size, samples - completed)
        left_indices = rng.integers(0, len(left), size=size)
        if exclude_same_index:
            right_indices = rng.integers(0, len(right) - 1, size=size)
            right_indices += right_indices >= left_indices
        else:
            right_indices = rng.integers(0, len(right), size=size)
        similarities = np.einsum(
            "ij,ij->i",
            left[left_indices],
            right[right_indices],
            optimize=True,
        )
        hits += int(np.count_nonzero(similarities >= threshold_cosine))
        completed += size
    rate = hits / samples
    standard_error = math.sqrt(rate * (1.0 - rate) / samples)
    return (
        rate,
        max(0.0, rate - 1.96 * standard_error),
        min(1.0, rate + 1.96 * standard_error),
    )


def main() -> None:
    sys.path.insert(0, str(KDD_ROOT))
    from src.embed_soft_f1 import build_expert_mean_embeddings

    gold: list[str] = []
    with TASKS.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                gold.extend(map(str, json.loads(line)["team_author_ids"]))
    gold = list(dict.fromkeys(gold))
    pool_ids = {
        label: read_column(path, "author_id") for label, path in POOLS.items()
    }
    all_ids = set(gold)
    for values in pool_ids.values():
        all_ids.update(values)

    vectors, audit = build_expert_mean_embeddings(
        ROOT / "soft_metric_inputs/author_history_papers_union.tsv",
        ROOT
        / "history_embeddings_openai_union/history_paper_embedding_ids.tsv",
        ROOT / "history_embeddings_openai_union/history_paper_embeddings.npy",
        all_ids,
    )
    if len(vectors) != len(all_ids):
        raise ValueError(f"missing vectors: {len(all_ids) - len(vectors)}")
    membership_path = (
        ROOT
        / "soft_metric_inputs/shared_citegraph_louvain_r1p5/best_membership.tsv"
    )
    with membership_path.open("r", encoding="utf-8", newline="") as handle:
        membership = {
            str(row["author_id"]): str(row["block_id"])
            for row in csv.DictReader(handle, delimiter="\t")
        }
    if any(author_id not in membership for author_id in all_ids):
        raise ValueError("shared CiteGraph membership does not cover all authors")

    samples = 200_000
    threshold_cosine = 1.0 - 0.3065
    rng = np.random.default_rng(13)
    gold_matrix = np.stack([vectors[author_id] for author_id in gold])
    gold_blocks = Counter(membership[author_id] for author_id in gold)
    rows: list[dict[str, object]] = []
    for label, author_ids in pool_ids.items():
        matrix = np.stack([vectors[author_id] for author_id in author_ids])
        within_rate, within_low, within_high = sampled_embedding_rate(
            matrix,
            matrix,
            samples=samples,
            threshold_cosine=threshold_cosine,
            rng=rng,
            exclude_same_index=True,
        )
        cross_rate, cross_low, cross_high = sampled_embedding_rate(
            matrix,
            gold_matrix,
            samples=samples,
            threshold_cosine=threshold_cosine,
            rng=rng,
            exclude_same_index=False,
        )
        pool_blocks = Counter(membership[author_id] for author_id in author_ids)
        within_denominator = len(author_ids) * (len(author_ids) - 1) // 2
        citegraph_within = sum(
            count * (count - 1) // 2 for count in pool_blocks.values()
        ) / within_denominator
        citegraph_cross = sum(
            pool_blocks[block] * gold_blocks.get(block, 0)
            for block in pool_blocks
        ) / (len(author_ids) * len(gold))
        rows.append(
            {
                "candidate_pool": label,
                "candidate_authors": len(author_ids),
                "gold_authors": len(gold),
                "embedding_threshold_cosine": threshold_cosine,
                "embedding_random_pairs_sampled": samples,
                "embedding_within_pool_match_rate": within_rate,
                "embedding_within_pool_ci95_low": within_low,
                "embedding_within_pool_ci95_high": within_high,
                "embedding_candidate_to_gold_match_rate": cross_rate,
                "embedding_candidate_to_gold_ci95_low": cross_low,
                "embedding_candidate_to_gold_ci95_high": cross_high,
                "citegraph_within_pool_match_rate": citegraph_within,
                "citegraph_candidate_to_gold_match_rate": citegraph_cross,
            }
        )
        print(json.dumps(rows[-1], indent=2), flush=True)

    output = ROOT / "soft_metric_inputs/soft_match_rate_audit.tsv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"embedding_audit={json.dumps(audit, sort_keys=True)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
