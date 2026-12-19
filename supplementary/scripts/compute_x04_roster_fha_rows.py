#!/usr/bin/env python3
"""Compute the DBLP X04 TaxaResp-roster/Gold-roster + FHA control rows.

The script intentionally reuses the exact frozen-history assignment and
structured-quality evaluator used for the paper's Table 3.  Only the roster
source changes; role embeddings, history evidence, top-m scoring, constrained
assignment, authority scores, task order, and macro averaging stay fixed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parents[2]
KDD_ROOT = HERE.parent / "expert_finding/OpeNTF/kdd"
DERIVE_PATH = KDD_ROOT / "scripts/derive_baseline_responsibility_assignments.py"
EVALUATOR_PATH = KDD_ROOT / "scripts/evaluate_structured_quality_assignments.py"
X03_PATH = HERE / "scripts/compute_x03_responsibility_metrics.py"
TAXARESP_DIR = KDD_ROOT / (
    "outputs/stage2_training/"
    "hybrid_tree_clean_seed13_v6_epoch3_projected_assignment_"
    "official_topm20_table_metrics"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "outputs/x04_roster_fha",
    )
    parser.add_argument("--top-m", type=int, default=3)
    parser.add_argument("--uniqueness-atol", type=float, default=1e-9)
    parser.add_argument(
        "--skip-uniqueness-check",
        action="store_true",
        help="Skip the expensive assignment uniqueness audit only.",
    )
    return parser.parse_args()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def size_mae(
    order: Sequence[str],
    gold: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[str]],
) -> float:
    return sum(
        abs(len(set(map(str, predictions.get(paper_id, [])))) - len(set(map(str, gold[paper_id]))))
        for paper_id in order
    ) / len(order)


def task_responsibility_connectivity(
    evaluator: Any,
    nodes: Sequence[Mapping[str, Any]],
    node_to_owner: Mapping[str, str],
    *,
    virtual_root_owner: str | None = None,
) -> float:
    """Return RespConn with the virtual root retained for its actual owner."""
    assigned_by_owner: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        node_id = str(node["node_id"])
        owner = node_to_owner.get(node_id)
        if owner is not None:
            assigned_by_owner[str(owner)].append(node_id)
    parent_by_node = {
        str(node["node_id"]): str(node["tree_parent_node_ids"][0])
        for node in nodes
    }
    return evaluator.responsibility_connectivity(
        assigned_by_owner,
        parent_by_node,
        virtual_root_owner=virtual_root_owner,
    )


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(KDD_ROOT))
    derive = load_module("x04_fha_derive", DERIVE_PATH)
    evaluator = load_module("x04_structured_evaluator", EVALUATOR_PATH)
    x03 = load_module("x04_direct_rmi", X03_PATH)

    paths = derive.dataset_paths()["dblp"]
    specs = [
        derive.FlatPredictionSpec(
            dataset="dblp",
            method="TaxaRespRoster",
            source_path=TAXARESP_DIR / "native_size_predictions.jsonl",
            roster_field="predictions",
            variants=(("fha", None),),
        ),
        derive.FlatPredictionSpec(
            dataset="dblp",
            method="OracleRoster",
            source_path=paths.canonical_tasks_jsonl,
            roster_field="team_author_ids",
            variants=(("fha", None),),
        ),
    ]

    assignment_manifests = []
    for spec in specs:
        assignment_manifests.extend(
            derive.export_flat_assignments(
                spec,
                paths,
                out_dir,
                args.top_m,
                args.uniqueness_atol,
                not args.skip_uniqueness_check,
            )
        )

    expected_paths = {
        "TaxaResp roster + FHA": out_dir
        / f"TaxaRespRoster-dblp-fha-fha-m{args.top_m}-assignments.jsonl",
        "Oracle roster + FHA": out_dir
        / f"OracleRoster-dblp-fha-fha-m{args.top_m}-assignments.jsonl",
    }

    eval_paths = evaluator.dataset_paths()["dblp"]
    eval_order, task_nodes = evaluator.load_task_nodes(eval_paths.role_records_jsonl)
    authority, authority_audit = evaluator.build_authority(eval_paths, task_nodes)
    gold_order, gold = derive.load_gold_teams(paths.canonical_tasks_jsonl)
    if set(eval_order) != set(gold_order):
        raise ValueError("Structured evaluator and canonical gold task sets differ")

    summaries = []
    per_task = []
    assignment_audits = {}
    for method_name, assignment_path in expected_paths.items():
        method = evaluator.MethodInput(
            dataset="dblp",
            method=method_name,
            assignment_path=assignment_path,
            format="fha",
        )
        structured, structured_per_task, assignment_audit = evaluator.evaluate_method(
            method,
            eval_order,
            task_nodes,
            authority,
        )
        predictions = derive.assignment_rosters(assignment_path)
        roster = derive.exact_roster_metrics(eval_order, gold, predictions)

        assignments, _ = evaluator.load_fha_assignments(assignment_path, task_nodes)
        direct_rmi_total = 0.0
        responsibility_connectivity_total = 0.0
        for paper_id in eval_order:
            predicted_team, node_to_owner = assignments.get(paper_id, ([], {}))
            direct_rmi_total += x03.task_x03_metrics(
                task_nodes[paper_id], predicted_team, node_to_owner
            )["direct_node_weighted_rmi"]
            responsibility_connectivity_total += task_responsibility_connectivity(
                evaluator, task_nodes[paper_id], node_to_owner
            )

        summary = {
            "dataset": "dblp",
            "method": method_name,
            "tasks": len(eval_order),
            "exact_f1_percent": roster["macro_exact_f1_percent"],
            "size_mae": size_mae(eval_order, gold, predictions),
            "functional_coverage_percent": 100.0
            * structured["functional_coverage"],
            "owner_fit_percent": 100.0 * structured["owner_fit"],
            "responsibility_connectivity_percent": 100.0
            * responsibility_connectivity_total
            / len(eval_order),
            "legacy_responsibility_compactness_percent": 100.0
            * structured["responsibility_compactness"],
            "direct_rmi_percent": 100.0
            * direct_rmi_total
            / len(eval_order),
            "mean_predicted_team_size": roster["mean_team_size"],
            "assignment_path": str(assignment_path),
        }
        summaries.append(summary)
        per_task.extend(structured_per_task)
        assignment_audits[method_name] = assignment_audit

    reference_respconn = []
    reference_inputs = [
        (
            "PTF + FHA",
            "fha",
            HERE.parent
            / "prediction/assignments/"
            "PTF-dblp-native_candidate_filtered-fha-m3-assignments.jsonl",
        ),
        ("Full TaxaResp", "taxaresp", TAXARESP_DIR),
    ]
    for method_name, assignment_format, assignment_path in reference_inputs:
        if assignment_format == "fha":
            reference_assignments, reference_audit = evaluator.load_fha_assignments(
                assignment_path, task_nodes
            )
        else:
            reference_assignments, reference_audit = evaluator.load_taxaresp_assignments(
                assignment_path, task_nodes
            )
        virtual_root_owner_by_paper = reference_audit.get(
            "virtual_root_owner_by_paper",
            {},
        )
        value = sum(
            task_responsibility_connectivity(
                evaluator,
                task_nodes[paper_id],
                reference_assignments.get(paper_id, ([], {}))[1],
                virtual_root_owner=virtual_root_owner_by_paper.get(paper_id),
            )
            for paper_id in eval_order
        ) / len(eval_order)
        reference_respconn.append(
            {
                "method": method_name,
                "paper_definition_respconn_percent": 100.0 * value,
            }
        )

    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set (500 tasks)",
            "roster_controls": (
                "TaxaResp native predicted roster or recorded gold roster; "
                "roster held fixed while FHA assigns every non-root task node"
            ),
            "fha": (
                f"mean top-{args.top_m} frozen role/history cosine, node-weighted "
                "global assignment, every roster member used when feasible"
            ),
            "metrics": (
                "Exact F1 and Size MAE from fixed rosters; FuncCov, OwnerFit, "
                "legacy compactness from the Table-3 evaluator; RespConn from "
                "the manuscript's active-owner connectivity definition, with "
                "the virtual root retained only for its actual owner; "
                "Direct RMI from X03"
            ),
        },
        "summary": summaries,
        "assignment_manifests": assignment_manifests,
        "reference_respconn_audit": reference_respconn,
        "authority_audit": authority_audit,
        "assignment_audits": assignment_audits,
    }
    result_path = out_dir / "x04_roster_fha_summary.json"
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    evaluator.write_tsv(out_dir / "structured_quality_per_task.tsv", per_task)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"summary={result_path}")


if __name__ == "__main__":
    main()
