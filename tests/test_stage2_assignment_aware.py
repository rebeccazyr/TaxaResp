from __future__ import annotations

import math

from src.stage2_assignment_aware import (
    assign_region_owners,
    cut_log_likelihood,
    decode_assignment_aware,
    independent_map_cut_set,
    top_k_cut_sets,
)


def test_top_k_cut_sets_is_exact_when_beam_covers_all_configurations() -> None:
    edges = [("root", "left"), ("root", "right")]
    probabilities = {edges[0]: 0.8, edges[1]: 0.3}

    candidates = top_k_cut_sets(edges, probabilities, beam_size=4)

    assert len(candidates) == 4
    assert candidates[0] == frozenset({edges[0]})
    assert set(candidates) == {
        frozenset(),
        frozenset({edges[0]}),
        frozenset({edges[1]}),
        frozenset(edges),
    }


def test_eta_zero_recovers_independent_map_partition() -> None:
    edges = [("root", "child")]
    probabilities = {edges[0]: 0.4}
    rankings = {
        "root": [("expert-a", 0.9), ("expert-b", 0.0)],
        "child": [("expert-b", 0.9), ("expert-a", 0.0)],
    }

    selected, candidate_count = decode_assignment_aware(
        nodes=["root", "child"],
        edges=edges,
        probabilities=probabilities,
        rankings=rankings,
        candidate_pool=["expert-a", "expert-b"],
        eta=0.0,
        beam_size=2,
    )

    assert candidate_count == 2
    assert frozenset(selected.cut_pairs) == independent_map_cut_set(edges, probabilities)
    assert selected.region_count == 1
    assert math.isclose(selected.assignment_score, 0.45)


def test_positive_eta_can_choose_assignment_preferred_cut() -> None:
    edge = ("root", "child")
    rankings = {
        "root": [("expert-a", 0.9), ("expert-b", 0.0)],
        "child": [("expert-b", 0.9), ("expert-a", 0.0)],
    }

    selected, _ = decode_assignment_aware(
        nodes=["root", "child"],
        edges=[edge],
        probabilities={edge: 0.4},
        rankings=rankings,
        candidate_pool=["expert-a", "expert-b"],
        eta=1.0,
        beam_size=2,
    )

    assert selected.cut_pairs == (edge,)
    assert selected.region_count == 2
    assert math.isclose(selected.assignment_score, 0.9)
    assert {expert_id for _, expert_id, _ in selected.selected} == {"expert-a", "expert-b"}


def test_cut_log_likelihood_is_normalized_by_tree_size() -> None:
    edges = [("root", "left"), ("root", "right")]
    probabilities = {edges[0]: 0.8, edges[1]: 0.25}

    score = cut_log_likelihood(edges, probabilities, {edges[0]})

    assert math.isclose(score, 0.5 * (math.log(0.8) + math.log(0.75)))


def test_assignment_utility_uses_node_weights_and_global_normalization() -> None:
    regions = [("root",), ("child",)]
    rankings = {
        "root": [("expert-a", 1.0)],
        "child": [("expert-b", 1.0)],
    }

    selected, score = assign_region_owners(
        regions,
        rankings,
        ["expert-a", "expert-b"],
        node_weights={"root": 9.0, "child": 1.0},
    )

    assert math.isclose(score, 1.0)
    assert sorted(value for _, _, value in selected) == [1.0, 9.0]
