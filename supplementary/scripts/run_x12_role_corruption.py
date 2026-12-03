#!/usr/bin/env python3
"""Run frozen-model role-description corruption for TaxaResp on DBLP.

For each seed, non-root role embeddings are ordered once.  Corruption rates use
nested prefixes of that order.  Every selected embedding is replaced by an
original embedding from another task at the same task-tree depth and a
different top-level task-tree branch.  All other inputs and both checkpoints
remain frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import compute_x04_partition_controls as base


def parse_number_list(text: str, caster: Any) -> tuple[Any, ...]:
    return tuple(caster(value.strip()) for value in text.split(",") if value.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base.HERE / "outputs/x12_role_corruption",
    )
    parser.add_argument("--rates", default="25,50,100")
    parser.add_argument("--seeds", default="13,21,42")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--python", default="python3")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_role_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [str(row["id"]) for row in csv.DictReader(handle, delimiter="\t")]


def role_structure(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_paper: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_paper[str(row["paper_id"])][str(row["node_id"])] = row

    output: dict[str, dict[str, Any]] = {}
    for paper_id, paper_rows in by_paper.items():
        parent_by_node: dict[str, str] = {}
        for node_id, row in paper_rows.items():
            if node_id == "__root__":
                continue
            parents = [str(value) for value in row.get("tree_parent_node_ids") or []]
            if len(parents) != 1:
                raise ValueError(f"{paper_id}/{node_id}: expected one task-tree parent")
            parent_by_node[node_id] = parents[0]

        cache: dict[str, tuple[int, str]] = {"__root__": (0, "__root__")}

        def visit(node_id: str) -> tuple[int, str]:
            cached = cache.get(node_id)
            if cached is not None:
                return cached
            parent = parent_by_node[node_id]
            parent_depth, parent_branch = visit(parent)
            value = (
                parent_depth + 1,
                node_id if parent == "__root__" else parent_branch,
            )
            cache[node_id] = value
            return value

        for node_id, row in paper_rows.items():
            depth, branch = visit(node_id)
            role_id = str(row["id"])
            output[role_id] = {
                "role_id": role_id,
                "paper_id": paper_id,
                "node_id": node_id,
                "node_name": str(row.get("node_name") or node_id),
                "depth": depth,
                "top_branch": branch,
                "is_root": node_id == "__root__",
            }
    return output


def build_replacement_plan(
    *,
    role_ids: Sequence[str],
    structure: Mapping[str, Mapping[str, Any]],
    seed: int,
) -> tuple[list[str], dict[str, str], dict[str, int]]:
    targets = [role_id for role_id in role_ids if not bool(structure[role_id]["is_root"])]
    rng = random.Random(seed)
    rng.shuffle(targets)
    by_depth: dict[int, list[str]] = defaultdict(list)
    for role_id in targets:
        by_depth[int(structure[role_id]["depth"])].append(role_id)

    replacement: dict[str, str] = {}
    fallback_counts = {
        "same_depth_different_branch": 0,
        "same_depth_different_node": 0,
        "different_task_only": 0,
    }
    for target_id in targets:
        target = structure[target_id]
        candidates = [
            source_id
            for source_id in by_depth[int(target["depth"])]
            if structure[source_id]["paper_id"] != target["paper_id"]
            and structure[source_id]["top_branch"] != target["top_branch"]
        ]
        policy = "same_depth_different_branch"
        if not candidates:
            candidates = [
                source_id
                for source_id in by_depth[int(target["depth"])]
                if structure[source_id]["paper_id"] != target["paper_id"]
                and structure[source_id]["node_id"] != target["node_id"]
            ]
            policy = "same_depth_different_node"
        if not candidates:
            candidates = [
                source_id
                for source_id in targets
                if structure[source_id]["paper_id"] != target["paper_id"]
            ]
            policy = "different_task_only"
        if not candidates:
            raise ValueError(f"No replacement candidate for {target_id}")
        replacement[target_id] = rng.choice(candidates)
        fallback_counts[policy] += 1
    return targets, replacement, fallback_counts


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_inference(
    *,
    args: argparse.Namespace,
    source_config: Mapping[str, Any],
    corrupted_embeddings: Path,
    run_dir: Path,
) -> None:
    source_paths = source_config["paths"]
    command = [
        "evaluate_stage2_cut_classifier_official.py",
        "--split-label",
        "official_test_role_corruption",
        "--sample-jsonl",
        str(base.resolve_kdd_path(source_paths["sample_jsonl"])),
        "--role-descriptions-jsonl",
        str(base.resolve_kdd_path(source_paths["role_descriptions_jsonl"])),
        "--role-ids-tsv",
        str(base.resolve_kdd_path(source_paths["role_ids_tsv"])),
        "--role-embeddings",
        str(corrupted_embeddings),
        "--history-author-papers-tsv",
        str(base.resolve_kdd_path(source_paths["history_author_papers_tsv"])),
        "--history-ids-tsv",
        str(base.resolve_kdd_path(source_paths["history_ids_tsv"])),
        "--history-embeddings",
        str(base.resolve_kdd_path(source_paths["history_embeddings_npy"])),
        "--history-paper-fos-weights-tsv",
        str(base.resolve_kdd_path(source_paths["history_paper_fos_weights_tsv"])),
        "--expert-profile-dir",
        str(base.resolve_kdd_path(source_paths["expert_profile_dir"])),
        "--fos-map-tsv",
        str(base.resolve_kdd_path(source_paths["fos_map_tsv"])),
        "--taxonomy-edges",
        str(base.resolve_kdd_path(source_config["taxonomy_edges"])),
        "--model-dir",
        str(base.resolve_kdd_path(source_config["model_dir"])),
        "--checkpoint",
        str(base.resolve_kdd_path(source_config["checkpoint"])),
        "--stage1-checkpoint",
        str(base.resolve_kdd_path(source_config["stage1_checkpoint"])),
        "--score-space",
        str(source_config["score_space"]),
        "--expert-profile-mode",
        str(source_config["expert_profile_mode"]),
        "--threshold",
        str(source_config["threshold"]),
        "--owner-decoder",
        str(source_config["owner_decoder"]),
        "--candidate-top-m",
        str(source_config["candidate_top_m"]),
        "--node-weight-mode",
        str(source_config["node_weight_mode"]),
        "--device",
        args.device,
        "--max-papers",
        str(args.max_papers),
        "--progress-every",
        str(args.progress_every),
        "--out-dir",
        str(run_dir),
    ]
    evaluator = base.load_module(
        "x12_role_corruption_inference",
        base.KDD_ROOT / "scripts/evaluate_stage2_cut_classifier_official.py",
    )
    previous_argv = sys.argv
    try:
        sys.argv = command
        evaluator.main()
    finally:
        sys.argv = previous_argv


def read_predictions(path: Path) -> dict[str, list[str]]:
    return {
        str(row["paper_id"]): base.dedupe(row.get("predictions") or [])
        for row in base.read_jsonl(path)
    }


def aggregate_results(
    *,
    out_dir: Path,
    source_config: Mapping[str, Any],
    rates: Sequence[int],
    seeds: Sequence[int],
) -> None:
    if str(base.KDD_ROOT) not in sys.path:
        sys.path.insert(0, str(base.KDD_ROOT))
    from src.embed_soft_f1 import (
        build_expert_mean_embeddings,
        evaluate_task as embed_evaluate_task,
        load_gold_teams,
    )

    structured = base.load_module(
        "x12_role_corruption_structured_eval",
        base.STRUCTURED_EVALUATOR,
    )
    source_paths = source_config["paths"]
    task_path = base.resolve_kdd_path(source_paths["sample_jsonl"])
    paper_order, gold_teams = load_gold_teams(task_path)
    run_specs: list[tuple[int, int, Path]] = [
        (0, 0, base.SOURCE_DIR)
    ] + [
        (rate, seed, out_dir / f"rate{rate}_seed{seed}")
        for rate in rates
        for seed in seeds
    ]
    predictions_by_run: dict[tuple[int, int], dict[str, list[str]]] = {}
    needed_experts = {expert for team in gold_teams.values() for expert in team}
    for rate, seed, directory in run_specs:
        predictions = read_predictions(directory / "native_size_predictions.jsonl")
        predictions_by_run[(rate, seed)] = predictions
        needed_experts.update(
            expert for team in predictions.values() for expert in team
        )

    history_root = base.KDD_ROOT / (
        "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_"
        "highconf2_histge5"
    )
    expert_vectors, vector_audit = build_expert_mean_embeddings(
        history_root / "test_history_embedding_inputs/author_history_papers.tsv",
        history_root
        / "test_history_embeddings_openai/history_paper_embedding_ids.tsv",
        history_root
        / "test_history_embeddings_openai/history_paper_embeddings.npy",
        needed_experts,
    )

    eval_paths = replace(
        structured.dataset_paths()["dblp"],
        role_records_jsonl=base.resolve_kdd_path(
            source_paths["role_descriptions_jsonl"]
        ),
    )
    structured_order, task_nodes = structured.load_task_nodes(
        eval_paths.role_records_jsonl
    )
    if set(paper_order) != set(structured_order):
        raise ValueError("Gold-team and structured-evaluation task sets differ")
    authority, authority_audit = structured.build_authority(eval_paths, task_nodes)

    per_run: list[dict[str, Any]] = []
    per_task: list[dict[str, Any]] = []
    for rate, seed, directory in run_specs:
        predictions = predictions_by_run[(rate, seed)]
        assignment, assignment_audit = structured.load_taxaresp_assignments(
            directory,
            task_nodes,
        )
        exact_values: list[float] = []
        embed_values: list[float] = []
        owner_values: list[float] = []
        for paper_id in paper_order:
            roster = predictions[paper_id]
            embed = embed_evaluate_task(
                roster,
                gold_teams[paper_id],
                expert_vectors,
                distance_threshold=0.3065,
            )
            assigned_roster, node_to_owner = assignment[paper_id]
            if set(roster) != set(assigned_roster):
                raise ValueError(f"Roster disagreement for {paper_id}")
            quality = structured.task_metrics(
                task_nodes[paper_id],
                assigned_roster,
                node_to_owner,
                authority,
            )
            exact = float(embed["exact_f1"])
            embed_f1 = float(embed["embed_soft_f1"])
            owner_fit = float(quality["owner_fit"])
            exact_values.append(exact)
            embed_values.append(embed_f1)
            owner_values.append(owner_fit)
            per_task.append(
                {
                    "rate_percent": rate,
                    "seed": seed,
                    "paper_id": paper_id,
                    "exact_f1_percent": 100.0 * exact,
                    "embed_soft_f1_percent": 100.0 * embed_f1,
                    "owner_fit_percent": 100.0 * owner_fit,
                }
            )
        manifest_summary = (
            json.loads(
                (directory / "corruption_summary.json").read_text(encoding="utf-8")
            )
            if rate
            else {
                "selected_roles": 0,
                "non_root_roles": 0,
                "actual_rate_percent": 0.0,
            }
        )
        per_run.append(
            {
                "rate_percent": rate,
                "seed": seed,
                "tasks": len(paper_order),
                "selected_roles": manifest_summary["selected_roles"],
                "non_root_roles": manifest_summary["non_root_roles"],
                "actual_rate_percent": manifest_summary["actual_rate_percent"],
                "exact_f1_percent": 100.0 * float(np.mean(exact_values)),
                "embed_soft_f1_percent": 100.0 * float(np.mean(embed_values)),
                "owner_fit_percent": 100.0 * float(np.mean(owner_values)),
                "assignment_source": assignment_audit["source_directory"],
            }
        )

    summary_rows: list[dict[str, Any]] = []
    for rate in (0, *rates):
        rows = [row for row in per_run if int(row["rate_percent"]) == rate]
        output: dict[str, Any] = {
            "rate_percent": rate,
            "runs": len(rows),
        }
        for metric in (
            "actual_rate_percent",
            "exact_f1_percent",
            "embed_soft_f1_percent",
            "owner_fit_percent",
        ):
            values = np.asarray([float(row[metric]) for row in rows])
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )
        summary_rows.append(output)

    base.write_tsv(out_dir / "per_run_metrics.tsv", per_run)
    base.write_tsv(out_dir / "per_task_metrics.tsv", per_task)
    base.write_tsv(out_dir / "summary.tsv", summary_rows)
    payload = {
        "protocol": {
            "dataset": "DBLP formal 2019 test set",
            "corruption": (
                "replace selected non-root role embeddings with original embeddings "
                "from another task at the same task-tree depth and a different "
                "top-level task-tree branch"
            ),
            "nested_rates_within_seed": True,
            "rates_percent": list(rates),
            "seeds": list(seeds),
            "frozen": "Stage-1 projection, Stage-2 boundary model, taxonomy, task inputs, and expert histories",
            "embed_soft_distance_threshold": 0.3065,
        },
        "vector_audit": vector_audit,
        "authority_audit": authority_audit,
        "summary": summary_rows,
    }
    (out_dir / "run_config_and_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    rates = tuple(sorted(set(parse_number_list(args.rates, int))))
    seeds = tuple(parse_number_list(args.seeds, int))
    if not rates or any(rate <= 0 or rate > 100 for rate in rates):
        raise SystemExit("--rates must contain integers in [1, 100]")
    if not seeds:
        raise SystemExit("--seeds must be nonempty")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    source_config = json.loads(
        (base.SOURCE_DIR / "run_config.json").read_text(encoding="utf-8")
    )
    source_paths = source_config["paths"]
    role_ids_path = base.resolve_kdd_path(source_paths["role_ids_tsv"])
    role_jsonl_path = base.resolve_kdd_path(source_paths["role_descriptions_jsonl"])
    embedding_path = base.resolve_kdd_path(source_paths["role_embeddings_npy"])
    role_ids = read_role_ids(role_ids_path)
    role_rows = base.read_jsonl(role_jsonl_path)
    structure = role_structure(role_rows)
    if set(role_ids) != set(structure):
        raise ValueError("Role IDs differ between the embedding index and JSONL")
    original = np.load(embedding_path).astype(np.float32)
    if original.shape[0] != len(role_ids):
        raise ValueError("Role embedding count differs from role ID count")
    row_by_id = {role_id: row for row, role_id in enumerate(role_ids)}

    for seed in seeds:
        target_order, replacement, fallback_counts = build_replacement_plan(
            role_ids=role_ids,
            structure=structure,
            seed=seed,
        )
        for rate in rates:
            run_dir = out_dir / f"rate{rate}_seed{seed}"
            complete = run_dir / "native_size_predictions.jsonl"
            if complete.is_file() and not args.force:
                print(f"skip_complete={run_dir}", flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            selected_count = int(math.floor(len(target_order) * rate / 100.0 + 0.5))
            selected_ids = target_order[:selected_count]
            corrupted = original.copy()
            manifest_rows = []
            for target_id in selected_ids:
                source_id = replacement[target_id]
                corrupted[row_by_id[target_id]] = original[row_by_id[source_id]]
                manifest_rows.append(
                    {
                        "target_role_id": target_id,
                        "target_paper_id": structure[target_id]["paper_id"],
                        "target_node_id": structure[target_id]["node_id"],
                        "target_node_name": structure[target_id]["node_name"],
                        "target_depth": structure[target_id]["depth"],
                        "target_top_branch": structure[target_id]["top_branch"],
                        "source_role_id": source_id,
                        "source_paper_id": structure[source_id]["paper_id"],
                        "source_node_id": structure[source_id]["node_id"],
                        "source_node_name": structure[source_id]["node_name"],
                        "source_depth": structure[source_id]["depth"],
                        "source_top_branch": structure[source_id]["top_branch"],
                    }
                )
            write_jsonl(run_dir / "corruption_manifest.jsonl", manifest_rows)
            summary = {
                "rate_percent_requested": rate,
                "seed": seed,
                "all_roles": len(role_ids),
                "root_roles_unchanged": len(role_ids) - len(target_order),
                "non_root_roles": len(target_order),
                "selected_roles": selected_count,
                "actual_rate_percent": 100.0 * selected_count / len(target_order),
                "replacement_pool_audit_over_all_non_root_roles": fallback_counts,
                "nested_target_prefix": True,
            }
            (run_dir / "corruption_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            fd, tmp_name = tempfile.mkstemp(
                prefix=f"taxaresp_role_corruption_r{rate}_s{seed}_",
                suffix=".npy",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                np.save(tmp_path, corrupted)
                print(
                    f"run_start rate={rate} seed={seed} selected={selected_count}/{len(target_order)}",
                    flush=True,
                )
                run_inference(
                    args=args,
                    source_config=source_config,
                    corrupted_embeddings=tmp_path,
                    run_dir=run_dir,
                )
                print(f"run_complete rate={rate} seed={seed}", flush=True)
            finally:
                tmp_path.unlink(missing_ok=True)

    if args.max_papers:
        print("debug_run_complete; aggregation skipped because --max-papers is set")
        return
    aggregate_results(
        out_dir=out_dir,
        source_config=source_config,
        rates=rates,
        seeds=seeds,
    )


if __name__ == "__main__":
    main()
