from src.stage1_hard_negative_mining import (
    balanced_round_robin_unique,
    compose_hardmix_negative_sample,
)


def test_balanced_round_robin_unique_covers_lists_by_rank() -> None:
    selected = balanced_round_robin_unique(
        [
            ["a", "shared", "d"],
            ["b", "shared", "e"],
            ["gold", "c", "f"],
        ],
        excluded=["gold"],
        limit=6,
    )

    assert selected == ["a", "b", "shared", "c", "d", "e"]


def test_compose_hardmix_is_deterministic_unique_and_fixed_budget() -> None:
    kwargs = {
        "author_pool": [f"a{i}" for i in range(20)],
        "gold_author_ids": ["a0", "a1"],
        "ranked_hard_author_ids": ["a0", "a2", "a2", "a3", "outside", "a4"],
        "total_size": 8,
        "hard_count": 3,
        "seed": 13,
        "sample_round": 2,
        "paper_id": "p1",
    }
    selected, sources = compose_hardmix_negative_sample(**kwargs)
    repeated, repeated_sources = compose_hardmix_negative_sample(**kwargs)

    assert selected == repeated
    assert sources == repeated_sources
    assert selected[:3] == ["a2", "a3", "a4"]
    assert sources == [1, 1, 1, 0, 0, 0, 0, 0]
    assert len(selected) == len(set(selected)) == 8
    assert not set(selected) & {"a0", "a1"}


def test_compose_hardmix_fills_missing_hard_candidates_with_uniform() -> None:
    selected, sources = compose_hardmix_negative_sample(
        [f"a{i}" for i in range(12)],
        ["a0"],
        ["a1"],
        total_size=6,
        hard_count=4,
        seed=7,
        sample_round=1,
        paper_id="p2",
    )

    assert selected[0] == "a1"
    assert sources == [1, 0, 0, 0, 0, 0]
    assert len(selected) == len(set(selected)) == 6
