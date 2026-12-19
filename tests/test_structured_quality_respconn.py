from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_structured_quality_assignments import (
    responsibility_connectivity,
    task_metrics,
)


PARENTS = {
    "left": "__root__",
    "left-child": "left",
    "right": "__root__",
    "right-child": "right",
}


def test_virtual_root_connects_top_level_branches() -> None:
    assignments = {"expert": ["left", "right"]}

    assert responsibility_connectivity(
        assignments,
        PARENTS,
        include_virtual_root=False,
    ) == 0.0
    assert responsibility_connectivity(assignments, PARENTS) == 1.0


def test_virtual_root_does_not_fill_missing_internal_ancestors() -> None:
    assignments = {"expert": ["left-child", "right-child"]}

    assert responsibility_connectivity(assignments, PARENTS) == 0.0


def test_inactive_experts_are_excluded() -> None:
    assignments = {
        "active": ["left", "left-child"],
        "inactive": [],
    }

    assert responsibility_connectivity(assignments, PARENTS) == 1.0


def test_task_metrics_reports_binary_respconn_separately_from_compactness() -> None:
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
        {"left": "expert", "right": "expert"},
        {"left": {"expert": 1.0}, "right": {"expert": 1.0}},
    )

    assert metrics["responsibility_connectivity"] == 1.0
    assert metrics["responsibility_compactness"] == 2.0 / 3.0
