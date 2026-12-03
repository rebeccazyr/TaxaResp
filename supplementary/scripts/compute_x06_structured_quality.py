#!/usr/bin/env python3
"""Complete X06 from saved cross-fitted rosters with the existing FHA evaluator.

No calibration or model fitting is performed here. Source predictions remain
unchanged. Empty-roster tasks remain in the 500-task macro averages.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from compute_x04_roster_fha_rows import (
    DERIVE_PATH,
    EVALUATOR_PATH,
    HERE,
    TAXARESP_DIR,
    load_module,
    size_mae,
    task_responsibility_connectivity,
)


BASE = HERE / "outputs/x06_vbnn_crossfit_calibration"
OUT = BASE / "structured_quality"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def native_full_tree_connectivity(evaluator, nodes, owners, raw_rows):
    """Retain the actually predicted virtual root for connectivity only.

    Root-only regions do not define active content owners. FHA never assigns
    the virtual root; its exported assignment is evaluated without adding one.
    """
    grouped = defaultdict(list)
    for node_id, owner in owners.items():
        grouped[owner].append(node_id)
    for row in raw_rows:
        region_nodes = row["node_ids"].split(",")
        if "__root__" in region_nodes and any(n != "__root__" for n in region_nodes):
            owner = row["assigned_author_id"]
            assert all(owners[n] == owner for n in region_nodes if n != "__root__")
            grouped[owner].append("__root__")
    parents = {str(n["node_id"]): str(n["tree_parent_node_ids"][0]) for n in nodes}
    return sum(evaluator.closure_size(v, parents) == len(v) for v in grouped.values()) / len(grouped)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    derive = load_module("x06_fha_derive", DERIVE_PATH)
    evaluator = load_module("x06_structured_evaluator", EVALUATOR_PATH)
    paths = derive.dataset_paths()["dblp"]
    order, gold = derive.load_gold_teams(paths.canonical_tasks_jsonl)
    source = BASE / "x06_vbnn_crossfit_predictions.jsonl"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    grouped = defaultdict(list)
    for row in derive.read_jsonl(source):
        grouped[row["method"]].append(row)
    labels = {
        "vBnn Crossfit Val-Selected Top-K": "vBnn Cross-fitted Top-K",
        "vBnn Crossfit Cal-Threshold": "vBnn Cross-fitted Threshold",
    }
    assert set(grouped) == set(labels)
    inputs = []
    manifests = []
    predicted_sources = {}
    for old_label, label in labels.items():
        rows = grouped[old_label]
        assert len(rows) == len(order) == 500
        assert len({str(r["paper_id"]) for r in rows}) == 500
        assert {str(r["paper_id"]) for r in rows} == set(order)
        for row in rows:
            assert set(row["ground_truth_author_ids"]) == set(gold[str(row["paper_id"])])
        slug = "topk" if old_label.endswith("Top-K") else "threshold"
        split_path = OUT / f"saved_crossfit_{slug}_rosters.jsonl"
        derive.write_jsonl(split_path, rows)
        spec = derive.FlatPredictionSpec(
            dataset="dblp",
            method=f"vBnn-Crossfit-{slug}",
            source_path=split_path,
            roster_field="predicted_author_ids",
            variants=(("native", None),),
        )
        print(f"FHA assignments: {label}", flush=True)
        manifest = derive.export_flat_assignments(spec, paths, OUT, 3, 1e-9, False)[0]
        assert manifest["rows"] == 500
        assert manifest["candidate_filter_removed_occurrences"] == 0
        assert set(manifest["status_counts"]) <= {"success", "empty_roster"}
        manifests.append(manifest)
        assignment_path = Path(manifest["output_file"])
        inputs.append(evaluator.MethodInput("dblp", label, assignment_path, "fha"))
        predicted_sources[label] = {
            str(row["paper_id"]): list(map(str, row["predicted_author_ids"]))
            for row in rows
        }

    top100_path = HERE.parent / "prediction/assignments/vBnn-dblp-native_stored100-fha-m3-assignments.jsonl"
    inputs.insert(0, evaluator.MethodInput("dblp", "vBnn-Top100", top100_path, "fha"))
    inputs.append(evaluator.MethodInput("dblp", "TaxaResp", TAXARESP_DIR, "taxaresp"))
    native_raw = defaultdict(list)
    for row in read_tsv(TAXARESP_DIR / "raw_region_assignments.tsv"):
        native_raw[row["paper_id"]].append(row)
    eval_paths = evaluator.dataset_paths()["dblp"]
    eval_order, task_nodes = evaluator.load_task_nodes(eval_paths.role_records_jsonl)
    assert set(eval_order) == set(order)
    print("Building shared historical-expertise evaluation scores", flush=True)
    authority, authority_audit = evaluator.build_authority(eval_paths, task_nodes)
    soft_rows = {labels[r["method"]]: r for r in read_tsv(BASE / "x06_vbnn_crossfit_summary.tsv")}
    summaries = []
    per_task = []
    assignment_audits = {}
    for item in inputs:
        print(f"Evaluating: {item.method}", flush=True)
        if item.format == "fha":
            assignments, audit = evaluator.load_fha_assignments(item.assignment_path, task_nodes)
        else:
            assignments, audit = evaluator.load_taxaresp_assignments(item.assignment_path, task_nodes)
        assert set(assignments) == set(order)
        rosters = {pid: roster for pid, (roster, _) in assignments.items()}
        if item.method in predicted_sources:
            assert rosters == predicted_sources[item.method], "FHA changed a saved roster"
        if item.method == "vBnn-Top100":
            assert all(len(v) == 100 for v in rosters.values())
        roster_metrics = derive.exact_roster_metrics(eval_order, gold, rosters)
        task_results = []
        for pid in eval_order:
            roster, owners = assignments[pid]
            values = evaluator.task_metrics(task_nodes[pid], roster, owners, authority)
            values["responsibility_connectivity"] = task_responsibility_connectivity(
                evaluator, task_nodes[pid], owners
            )
            values["responsibility_connectivity_non_root"] = values["responsibility_connectivity"]
            if item.format == "taxaresp":
                values["responsibility_connectivity"] = native_full_tree_connectivity(
                    evaluator, task_nodes[pid], owners, native_raw[pid]
                )
            record = {"method": item.method, "paper_id": pid, "team_size": len(roster), **values}
            task_results.append(record)
            per_task.append(record)
        summary = {
            "method": item.method,
            "tasks": len(eval_order),
            "exact_f1_percent": roster_metrics["macro_exact_f1_percent"],
            "size_mae": size_mae(eval_order, gold, rosters),
            "mean_predicted_size": roster_metrics["mean_team_size"],
            "empty_prediction_tasks": roster_metrics["empty_rosters"],
        }
        for metric in (
            "functional_coverage", "owner_fit", "expertise_diversity",
            "responsibility_connectivity", "load_imbalance", "responsibility_compactness",
            "responsibility_connectivity_non_root",
        ):
            summary[f"{metric}_percent"] = 100 * sum(r[metric] for r in task_results) / len(eval_order)
        if item.method in soft_rows:
            row = soft_rows[item.method]
            assert abs(summary["exact_f1_percent"] - float(row["exact_f1_percent"])) < 1e-9
            assert abs(summary["size_mae"] - float(row["size_mae"])) < 1e-9
            summary["embed_soft_f1_percent"] = float(row["embed_soft_f1_percent"])
            summary["citegraph_soft_f1_percent"] = float(row["citegraph_soft_f1_percent"])
        elif item.method == "TaxaResp":
            embed = read_tsv(TAXARESP_DIR / "embed_soft_f1/metrics_summary.tsv")[0]
            cite = read_tsv(TAXARESP_DIR / "citegraph_soft_f1/metrics_summary.tsv")[0]
            assert abs(summary["exact_f1_percent"] - 100 * float(embed["macro_exact_f1"])) < 1e-9
            summary["embed_soft_f1_percent"] = 100 * float(embed["macro_embed_soft_f1"])
            summary["citegraph_soft_f1_percent"] = 100 * float(cite["macro_citegraph_soft_f1"])
        else:
            # Existing manuscript-rounded soft scores; no new soft evaluation.
            summary["embed_soft_f1_percent"] = 7.3
            summary["citegraph_soft_f1_percent"] = 7.1
        summaries.append(summary)
        assignment_audits[item.method] = audit
        print(json.dumps(summary), flush=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    evaluator.write_tsv(OUT / "x06_complete_metrics.tsv", summaries)
    evaluator.write_tsv(OUT / "x06_structured_per_task.tsv", per_task)
    payload = {
        "calibration_protocol": json.loads((BASE / "run_config.json").read_text()),
        "prediction_source_sha256": source_hash,
        "evaluation": {
            "dataset": "DBLP original 1898-expert pool; all 500 test tasks",
            "fha_top_m": 3,
            "fha_uniqueness_audit": "skipped; assignment objective unchanged",
            "empty_roster_tasks": "included, following existing evaluator conventions",
            "respconn": "fraction of active content owners with connected assigned nodes; retain the virtual root only where actually assigned in native TaxaResp regions; FHA outputs contain no root assignment",
            "respconn_non_root_audit": "also exported separately; TaxaResp is 89.6445% when its predicted virtual root is removed",
            "top100_soft_scores": "existing manuscript-rounded values",
        },
        "assignment_manifests": manifests,
        "authority_audit": authority_audit,
        "assignment_audits": assignment_audits,
        "summary": summaries,
    }
    (OUT / "run_config_and_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {OUT / 'x06_complete_metrics.tsv'}", flush=True)


if __name__ == "__main__":
    main()
