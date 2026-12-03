from __future__ import annotations

import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import (
    region_expert_score,
    teacher_labels_bruteforce,
)
from scripts.compare_bruteforce_dp_teacher_labels_train import exact_owner_dp_teacher_labels


def test_owner_dp_matches_bruteforce_on_random_trees_with_missing_scores() -> None:
    for region_score_mode in ("mean_valid", "mean_all"):
        for seed in range(100):
            rng = random.Random(seed)
            node_count = rng.randint(3, 8)
            team_size = rng.randint(1, min(4, node_count))
            nodes = ["__root__", *[f"node-{idx}" for idx in range(1, node_count)]]
            edges = [(nodes[rng.randrange(idx)], nodes[idx]) for idx in range(1, node_count)]
            team = [f"expert-{idx}" for idx in range(team_size)]
            scores = {}
            for node_id in nodes:
                for expert_id in team:
                    if rng.random() > 0.2:
                        scores[(node_id, expert_id)] = rng.uniform(-0.5, 1.0)

            brute_cut, _, brute_j, _, _, _ = teacher_labels_bruteforce(
                nodes,
                edges,
                team,
                scores,
                region_score_mode=region_score_mode,
            )
            dp = exact_owner_dp_teacher_labels(
                nodes,
                edges,
                team,
                scores,
                region_score_mode=region_score_mode,
            )

            if brute_j == -math.inf:
                assert dp.best_j == -math.inf
            else:
                assert math.isclose(dp.best_j, brute_j, abs_tol=1e-10, rel_tol=1e-10)
                assert len(dp.cut_edges) == len(brute_cut) == team_size - 1


def test_mean_all_region_score_penalizes_missing_node_coverage() -> None:
    region = ["u1", "u2", "u3"]
    scores = {("u1", "expert"): 0.9, ("u2", "expert"): 0.6}

    assert math.isclose(
        region_expert_score(region, "expert", scores, score_mode="mean_valid"),
        0.75,
    )
    assert math.isclose(
        region_expert_score(region, "expert", scores, score_mode="mean_all"),
        0.5,
    )
    assert region_expert_score(region, "missing", scores, score_mode="mean_all") == -math.inf


def test_owner_dp_exact_support_count_pruning_matches_bruteforce() -> None:
    nodes = ["__root__", "a", "b", "c", "d"]
    edges = [
        ("__root__", "a"),
        ("a", "b"),
        ("a", "c"),
        ("c", "d"),
    ]
    team = ["e0", "e1", "e2"]
    # Exactly three nodes have any expert support, so every valid three-region
    # partition must put exactly one supported node in each region.
    scores = {
        ("__root__", "e0"): 0.8,
        ("__root__", "e1"): 0.1,
        ("b", "e1"): 0.9,
        ("b", "e2"): 0.2,
        ("d", "e2"): 0.7,
        ("d", "e0"): 0.3,
    }

    for region_score_mode in ("mean_valid", "mean_all"):
        _, _, brute_j, _, _, _ = teacher_labels_bruteforce(
            nodes,
            edges,
            team,
            scores,
            region_score_mode=region_score_mode,
        )
        dp = exact_owner_dp_teacher_labels(
            nodes,
            edges,
            team,
            scores,
            region_score_mode=region_score_mode,
        )
        assert math.isclose(dp.best_j, brute_j, abs_tol=1e-10, rel_tol=1e-10)
        assert len(dp.cut_edges) == len(team) - 1
