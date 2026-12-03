#!/usr/bin/env python3
"""Compute the X03 responsibility-mass diagnostics for Table-3 assignments.

The script reuses the frozen assignment loaders from the Table-3 evaluator so
that roster handling, the RarestFirst skill-to-node bridge, and TaxaResp region
decoding remain identical to the published structured-quality evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS_ROOT = REPO_ROOT.parent
DEFAULT_KDD_ROOT = DOWNLOADS_ROOT / "expert_finding/OpeNTF/kdd"
DEFAULT_ASSIGNMENT_DIR = DOWNLOADS_ROOT / "prediction/assignments"
DEFAULT_OUT_JSON = REPO_ROOT / "outputs/x03_responsibility_metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kdd-root", type=Path, default=DEFAULT_KDD_ROOT)
    parser.add_argument(
        "--assignment-dir", type=Path, default=DEFAULT_ASSIGNMENT_DIR
    )
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    return parser.parse_args()


def load_table3_evaluator(kdd_root: Path) -> Any:
    module_path = kdd_root / "scripts/evaluate_structured_quality_assignments.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Table-3 evaluator not found: {module_path}")
    if str(kdd_root) not in sys.path:
        sys.path.insert(0, str(kdd_root))
    # The evaluator imports its authority builder (and therefore PyTorch) at
    # module load time. X03 needs only its assignment/task-tree loaders, so a
    # narrow stub keeps this diagnostic runnable without the training stack.
    stage1_stub = types.ModuleType("src.stage1_smoke_training")
    stage1_stub.load_author_node_history_weights_from_paper_fos = None
    sys.modules["src.stage1_smoke_training"] = stage1_stub
    spec = importlib.util.spec_from_file_location("table3_evaluator", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def normalized_population_cv(loads: Sequence[float]) -> float:
    team_size = len(loads)
    if team_size <= 1:
        return 0.0
    values = np.asarray(loads, dtype=np.float64)
    mean = float(np.mean(values))
    if mean <= 0.0:
        return 0.0
    value = float(np.std(values, ddof=0) / mean / math.sqrt(team_size - 1))
    return min(1.0, max(0.0, value))


def task_x03_metrics(
    nodes: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    node_to_owner: Mapping[str, str],
) -> dict[str, float]:
    team = list(dict.fromkeys(str(value) for value in roster if str(value)))
    if not team:
        return {
            "all_node_weighted_rmi": 0.0,
            "direct_node_weighted_rmi": 0.0,
            "direct_node_count_imbalance": 0.0,
            "max_concept_share": 0.0,
            "max_direct_concept_share": 0.0,
            "max_direct_weight_share": 0.0,
        }

    team_set = set(team)
    all_weight_load = defaultdict(float)
    all_count_load = defaultdict(float)
    direct_weight_load = defaultdict(float)
    direct_count_load = defaultdict(float)
    direct_weight_total = 0.0
    direct_count_total = 0

    for node in nodes:
        node_id = str(node["node_id"])
        owner = node_to_owner.get(node_id)
        if owner is None:
            continue
        owner = str(owner)
        if owner not in team_set:
            raise ValueError(f"Node owner {owner} is outside the evaluated roster")
        weight = float(node.get("node_weight") or 1.0)
        all_weight_load[owner] += weight
        all_count_load[owner] += 1.0
        if bool(node.get("is_direct")):
            direct_weight_load[owner] += weight
            direct_count_load[owner] += 1.0
            direct_weight_total += weight
            direct_count_total += 1

    all_loads = [all_weight_load[expert_id] for expert_id in team]
    all_count_loads = [all_count_load[expert_id] for expert_id in team]
    direct_weight_loads = [direct_weight_load[expert_id] for expert_id in team]
    direct_count_loads = [direct_count_load[expert_id] for expert_id in team]
    max_count_share = (
        max(direct_count_loads) / direct_count_total
        if direct_count_total > 0
        else 0.0
    )
    max_weight_share = (
        max(direct_weight_loads) / direct_weight_total
        if direct_weight_total > 0.0
        else 0.0
    )
    max_concept_share = (
        max(all_count_loads) / len(nodes) if nodes else 0.0
    )
    return {
        "all_node_weighted_rmi": normalized_population_cv(all_loads),
        "direct_node_weighted_rmi": normalized_population_cv(
            direct_weight_loads
        ),
        "direct_node_count_imbalance": normalized_population_cv(
            direct_count_loads
        ),
        "max_concept_share": float(max_concept_share),
        "max_direct_concept_share": float(max_count_share),
        "max_direct_weight_share": float(max_weight_share),
    }


def load_assignments(
    evaluator: Any,
    method: Mapping[str, Any],
    task_nodes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Mapping[str, tuple[list[str], dict[str, str]]]:
    method_format = str(method["format"])
    path = Path(method["path"])
    if method_format == "rarest_skill":
        assignments, _ = evaluator.load_rarest_assignments(path, task_nodes)
    elif method_format == "fha":
        assignments, _ = evaluator.load_fha_assignments(path, task_nodes)
    elif method_format == "taxaresp":
        assignments, _ = evaluator.load_taxaresp_assignments(path, task_nodes)
    else:
        raise ValueError(f"Unknown assignment format: {method_format}")
    return assignments


def method_specs(kdd_root: Path, assignment_dir: Path) -> dict[str, list[dict[str, Any]]]:
    dblp_taxaresp = (
        kdd_root
        / "outputs/stage2_training/"
        "hybrid_tree_clean_seed13_v6_epoch3_projected_assignment_"
        "official_topm20_table_metrics"
    )
    uspto_taxaresp = (
        kdd_root
        / "outputs/stage2_training/"
        "uspto_grounded_gpt5mini_openai1536_hierarchy_student_seed13_"
        "formal_test_2019_fixed_threshold0p70_topm20_maxweighted"
    )
    return {
        "dblp": [
            {
                "method": "RarestFirst",
                "format": "rarest_skill",
                "path": assignment_dir
                / "RarestFirst-dblp-large_weight-implicit-assignments.jsonl",
            },
            {
                "method": "vBnn + FHA",
                "format": "fha",
                "path": assignment_dir
                / "vBnn-dblp-native_stored100-fha-m3-assignments.jsonl",
            },
            {
                "method": "TNTRec + FHA",
                "format": "fha",
                "path": assignment_dir
                / "TNTRec-dblp-native-fha-m3-assignments.jsonl",
            },
            {
                "method": "PTF + FHA",
                "format": "fha",
                "path": assignment_dir
                / "PTF-dblp-native_candidate_filtered-fha-m3-assignments.jsonl",
            },
            {
                "method": "TaxaResp",
                "format": "taxaresp",
                "path": dblp_taxaresp,
            },
        ],
        "uspto": [
            {
                "method": "RarestFirst",
                "format": "rarest_skill",
                "path": assignment_dir
                / "RarestFirst-uspto-large_weight-implicit-assignments.jsonl",
            },
            {
                "method": "vBnn + FHA",
                "format": "fha",
                "path": assignment_dir
                / "vBnn-uspto-native_stored100-fha-m3-assignments.jsonl",
            },
            {
                "method": "TNTRec + FHA",
                "format": "fha",
                "path": assignment_dir
                / "TNTRec-uspto-native-fha-m3-assignments.jsonl",
            },
            {
                "method": "PTF + FHA",
                "format": "fha",
                "path": kdd_root
                / "outputs/asonam25_2_uspto_evaluation/structured_quality/"
                "assignments/PTF-uspto-native_candidate_filtered-fha-m3-"
                "assignments.jsonl",
            },
            {
                "method": "TaxaResp",
                "format": "taxaresp",
                "path": uspto_taxaresp,
            },
        ],
    }


def main() -> None:
    args = parse_args()
    kdd_root = args.kdd_root.resolve()
    assignment_dir = args.assignment_dir.resolve()
    evaluator = load_table3_evaluator(kdd_root)
    paths_by_dataset = evaluator.dataset_paths()
    specs_by_dataset = method_specs(kdd_root, assignment_dir)

    results: list[dict[str, Any]] = []
    per_task: list[dict[str, Any]] = []
    for dataset in ("dblp", "uspto"):
        order, task_nodes = evaluator.load_task_nodes(
            paths_by_dataset[dataset].role_records_jsonl
        )
        for method in specs_by_dataset[dataset]:
            assignments = load_assignments(evaluator, method, task_nodes)
            totals: defaultdict[str, float] = defaultdict(float)
            for paper_id in order:
                roster, node_to_owner = assignments.get(paper_id, ([], {}))
                metrics = task_x03_metrics(
                    task_nodes[paper_id], roster, node_to_owner
                )
                for key, value in metrics.items():
                    totals[key] += value
                per_task.append(
                    {
                        "dataset": dataset,
                        "method": method["method"],
                        "paper_id": paper_id,
                        "team_size": len(roster),
                        "direct_node_count": sum(
                            int(bool(node.get("is_direct")))
                            for node in task_nodes[paper_id]
                        ),
                        **metrics,
                    }
                )
            summary = {
                "dataset": dataset,
                "method": method["method"],
                "tasks": len(order),
                **{
                    key: float(value / len(order))
                    for key, value in totals.items()
                },
            }
            results.append(summary)
            print(
                f"{dataset}\t{method['method']}\t"
                f"{summary['all_node_weighted_rmi'] * 100:.6f}\t"
                f"{summary['direct_node_weighted_rmi'] * 100:.6f}\t"
                f"{summary['direct_node_count_imbalance'] * 100:.6f}\t"
                f"{summary['max_concept_share'] * 100:.6f}\t"
                f"{summary['max_direct_concept_share'] * 100:.6f}\t"
                f"{summary['max_direct_weight_share'] * 100:.6f}"
            )

    payload = {
        "protocol": {
            "population": "500 formal 2019 test tasks per dataset",
            "macro_averaging": "compute each metric per task, then average",
            "roster_policy": (
                "deduplicated native-size predicted roster; zero-load members retained"
            ),
            "rmi": (
                "population coefficient of variation divided by sqrt(K-1); "
                "zero for K <= 1 or zero total responsibility mass"
            ),
            "all_node_weighted_rmi": (
                "RMI over all non-root task-tree nodes using propagated node weights"
            ),
            "direct_node_weighted_rmi": (
                "RMI over direct nodes only using their annotated weights"
            ),
            "direct_node_count_imbalance": (
                "RMI over direct nodes only with unit weight per direct concept"
            ),
            "max_concept_share": (
                "maximum owner non-root task-tree node count divided by total "
                "non-root task-tree node count"
            ),
            "max_direct_concept_share": (
                "maximum owner direct-node count divided by task direct-node count"
            ),
            "max_direct_weight_share": (
                "diagnostic only: maximum owner direct weight divided by total "
                "task direct weight"
            ),
            "empty_roster_policy": "all metrics are zero",
        },
        "summary": results,
        "per_task": per_task,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
