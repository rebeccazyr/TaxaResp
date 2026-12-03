from __future__ import annotations

from src.stage2_responsibility_ablations import (
    local_teacher_edge_labels,
    merge_owner_responsibilities,
    select_independent_region_owners,
)


def test_local_teacher_labels_only_edges_with_two_valid_endpoint_owners() -> None:
    result = local_teacher_edge_labels(
        nodes=["root", "left", "right", "unsupported"],
        edges=[
            ("root", "left"),
            ("root", "right"),
            ("right", "unsupported"),
        ],
        gold_authors=["author-a", "author-b"],
        scores={
            ("root", "author-a"): 0.9,
            ("root", "author-b"): 0.1,
            ("left", "author-a"): 0.8,
            ("left", "author-b"): 0.2,
            ("right", "author-a"): 0.3,
            ("right", "author-b"): 0.7,
        },
    )

    assert result.node_owners == {
        "root": "author-a",
        "left": "author-a",
        "right": "author-b",
    }
    assert result.edge_labels == {
        ("root", "left"): 0,
        ("root", "right"): 1,
    }
    assert result.edge_skip_reasons == {
        ("right", "unsupported"): "missing_child_positive_candidate_set"
    }
    assert result.effective_edge_count == 2


def test_local_teacher_ties_follow_gold_author_order() -> None:
    result = local_teacher_edge_labels(
        nodes=["node"],
        edges=[],
        gold_authors=["author-b", "author-a"],
        scores={
            ("node", "author-a"): 0.5,
            ("node", "author-b"): 0.5,
        },
    )

    assert result.node_owners["node"] == "author-b"


def test_independent_owner_selection_and_merge_deduplicate_team() -> None:
    regions = [
        ["__root__", "node-a"],
        ["node-b"],
        ["node-c", "node-d"],
    ]
    selected = select_independent_region_owners(
        [
            {"expert-a": 0.9, "expert-b": 0.2},
            {"expert-a": 0.8, "expert-b": 0.7},
            {"expert-a": 0.1, "expert-b": 1.0},
        ]
    )
    merged = merge_owner_responsibilities(regions=regions, selected=selected)

    assert selected == [
        (0, "expert-a", 0.9),
        (1, "expert-a", 0.8),
        (2, "expert-b", 1.0),
    ]
    assert [item.expert_id for item in merged] == ["expert-a", "expert-b"]
    assert merged[0].source_region_indices == (0, 1)
    assert merged[0].node_ids == ("node-a", "node-b")
    assert merged[0].score == 1.7000000000000002
    assert merged[1].node_ids == ("node-c", "node-d")


def test_independent_owner_ties_are_deterministic() -> None:
    selected = select_independent_region_owners(
        [{"expert-z": 1.0, "expert-a": 1.0}]
    )

    assert selected == [(0, "expert-a", 1.0)]
