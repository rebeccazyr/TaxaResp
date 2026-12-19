from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_structured_quality_assignments import (
    load_taxaresp_assignments,
    responsibility_connectivity,
    task_metrics,
)


PARENTS = {
    "left": "__root__",
    "left-child": "left",
    "right": "__root__",
    "right-child": "right",
    "third": "__root__",
}


def test_unassigned_virtual_root_does_not_connect_top_level_branches() -> None:
    assignments = {"expert": ["left", "right"]}

    assert responsibility_connectivity(assignments, PARENTS) == 0.0


def test_actual_root_owner_connects_top_level_branches() -> None:
    assignments = {"expert": ["left", "right"]}

    assert responsibility_connectivity(
        assignments,
        PARENTS,
        virtual_root_owner="expert",
    ) == 1.0


def test_virtual_root_does_not_fill_missing_internal_ancestors() -> None:
    assignments = {"expert": ["left-child", "right-child"]}

    assert responsibility_connectivity(
        assignments,
        PARENTS,
        virtual_root_owner="expert",
    ) == 0.0


def test_root_is_not_shared_with_other_experts() -> None:
    assignments = {
        "root-owner": ["left"],
        "other": ["right", "third"],
    }

    assert responsibility_connectivity(
        assignments,
        PARENTS,
        virtual_root_owner="root-owner",
    ) == 0.5


def test_inactive_experts_are_excluded() -> None:
    assignments = {
        "active": ["left", "left-child"],
        "inactive": [],
    }

    assert responsibility_connectivity(assignments, PARENTS) == 1.0


def test_task_metrics_uses_explicit_root_assignment() -> None:
    nodes = [
        {
            "id": "paper::left",
            "node_id": "left",
            "tree_parent_node_ids": ["__root__"],
            "node_weight": 1.0,
        },
        {
            "id": "paper::right",
            "node_id": "right",
            "tree_parent_node_ids": ["__root__"],
            "node_weight": 1.0,
        },
    ]
    metrics = task_metrics(
        nodes,
        ["expert"],
        {"__root__": "expert", "left": "expert", "right": "expert"},
        {"left": {"expert": 1.0}, "right": {"expert": 1.0}},
    )

    assert metrics["responsibility_connectivity"] == 1.0
    assert metrics["responsibility_compactness"] == 2.0 / 3.0


def test_taxaresp_loader_recovers_root_owner_from_raw_regions(tmp_path: Path) -> None:
    (tmp_path / "native_size_predictions.jsonl").write_text(
        '{"paper_id":"paper","predictions":["expert"]}\n',
        encoding="utf-8",
    )
    (tmp_path / "region_assignments.tsv").write_text(
        "paper_id\tassigned_author_id\tnode_ids\n"
        "paper\texpert\tleft,right\n",
        encoding="utf-8",
    )
    (tmp_path / "raw_region_assignments.tsv").write_text(
        "paper_id\tassigned_author_id\tnode_ids\n"
        "paper\texpert\t__root__,left,right\n",
        encoding="utf-8",
    )
    task_nodes = {
        "paper": [
            {"node_id": "left"},
            {"node_id": "right"},
        ]
    }

    assignments, audit = load_taxaresp_assignments(tmp_path, task_nodes)

    assert assignments["paper"] == (
        ["expert"],
        {"left": "expert", "right": "expert"},
    )
    assert audit["virtual_root_owner_by_paper"] == {"paper": "expert"}
