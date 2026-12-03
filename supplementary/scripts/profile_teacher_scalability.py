#!/usr/bin/env python3
"""Profile the formal DBLP structured teacher by task size."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kdd-root",
        type=Path,
        default=REPO_ROOT,
    )
    parser.add_argument("--max-papers", type=int, default=3000)
    parser.add_argument("--start-paper", type=int, default=1)
    parser.add_argument(
        "--paper-index-file",
        type=Path,
        default=None,
        help="Optional newline-delimited one-based paper indices to profile.",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--max-team-size",
        type=int,
        default=0,
        help="Skip DP when team size exceeds this value; 0 disables the cap.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/r4q4_teacher_scaling/formal_profile"),
    )
    parser.add_argument(
        "--skip-memory-pass",
        action="store_true",
        help="Skip the second DP pass used to measure Python-heap peak memory.",
    )
    return parser.parse_args()


class PeakRssSampler:
    def __init__(self, interval_seconds: float = 0.002) -> None:
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.peak_bytes = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.peak_bytes = max(
                    self.peak_bytes,
                    self.process.memory_info().rss,
                )
            except psutil.Error:
                return

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        return self.peak_bytes


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def describe(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "median": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def grouped_summary(rows: list[dict[str, object]], key: str) -> dict[str, object]:
    output: dict[str, object] = {}
    for label in sorted({str(row[key]) for row in rows}):
        selected = [row for row in rows if str(row[key]) == label]
        output[label] = {
            "tasks": len(selected),
            "dp_ms": describe([float(row["dp_ms"]) for row in selected]),
            "dp_python_peak_mb": describe(
                [float(row["dp_python_peak_mb"]) for row in selected]
            ),
            "surviving_states_total": describe(
                [float(row["dp_state_count_total"]) for row in selected]
            ),
            "max_node_frontier": describe(
                [float(row["dp_state_count_max_node"]) for row in selected]
            ),
        }
    return output


def main() -> None:
    args = parse_args()
    kdd_root = args.kdd_root.resolve()
    if str(kdd_root) not in sys.path:
        sys.path.insert(0, str(kdd_root))

    from scripts.bruteforce_teacher_labels_train import (  # noqa: PLC0415
        task_node_expert_scores,
        tree_nodes_and_edges,
    )
    from scripts.compare_bruteforce_dp_teacher_labels_train import (  # noqa: PLC0415
        exact_owner_dp_teacher_labels,
    )
    from scripts.evaluate_stage1_trained_topm_union import load_model  # noqa: PLC0415
    from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: PLC0415
        MinimalTreeResolver,
        UntrainedTaxonomyAssigner,
        load_child_to_parents,
    )
    from src.stage1_smoke_training import (  # noqa: PLC0415
        Stage1Paths,
        load_fos_name_to_id,
        load_tasks,
    )

    data_root = kdd_root / "outputs"
    split_root = data_root / (
        "role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2"
    )
    role_root = data_root / (
        "dblp_role_descriptions_gpt5mini_grounded_ancestor_owned/train_5000"
    )
    sample_jsonl = data_root / "stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl"
    checkpoint = kdd_root / (
        "cache/stage1_grounded_ancestor_owned_validation_selected_checkpoints/"
        "dblp/checkpoint_epoch_0005.pt"
    )
    taxonomy_edges = kdd_root.parent / "data/dblp/13.FieldOfStudyChildren.nt"
    paths = Stage1Paths(
        sample_jsonl=sample_jsonl,
        role_descriptions_jsonl=role_root / "stage1_task_node_role_descriptions.jsonl",
        role_ids_tsv=role_root / "role_description_embedding_ids.tsv",
        role_embeddings_npy=role_root / "role_description_embeddings.npy",
        history_author_papers_tsv=(
            split_root / "train_history_paper_embeddings_inputs/author_history_papers.tsv"
        ),
        history_ids_tsv=(
            split_root / "train_history_paper_embeddings_inputs/history_paper_embedding_ids.tsv"
        ),
        history_embeddings_npy=(
            split_root / "train_history_paper_embeddings_inputs/history_paper_embeddings.npy"
        ),
        history_paper_fos_weights_tsv=(
            split_root / "train_history_paper_embeddings_inputs/history_paper_fos_weights.tsv"
        ),
        expert_profile_dir=data_root / "expert_profile_cutoffs/pre_2018_for_valid_2018",
        fos_map_tsv=kdd_root.parent / "data/dblp/FieldsOfStudy.txt",
    )

    required = [
        sample_jsonl,
        checkpoint,
        taxonomy_edges,
        *[Path(value) for value in paths.__dict__.values() if value],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "per_task_profile.tsv"

    process = psutil.Process()
    rss_at_start = process.memory_info().rss
    sampler = PeakRssSampler()
    sampler.start()
    wall_started = time.perf_counter()
    init_started = time.perf_counter()

    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    load_limit = args.start_paper - 1 + args.max_papers
    loaded_tasks = load_tasks(
        sample_jsonl,
        paths.role_descriptions_jsonl,
        name_to_fos_id,
        max_papers=load_limit,
    )
    if args.paper_index_file is not None:
        selected_indices = {
            int(line.strip())
            for line in args.paper_index_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        indexed_tasks = [
            (paper_index, task)
            for paper_index, task in enumerate(loaded_tasks, start=1)
            if paper_index in selected_indices
        ]
        missing_indices = selected_indices - {index for index, _ in indexed_tasks}
        if missing_indices:
            raise ValueError(f"Paper indices not loaded: {sorted(missing_indices)}")
    else:
        indexed_tasks = list(
            enumerate(
                loaded_tasks[args.start_paper - 1 : load_limit],
                start=args.start_paper,
            )
        )
    tasks = [task for _, task in indexed_tasks]

    role_rows_by_paper: dict[str, list[dict[str, object]]] = {}
    with paths.role_descriptions_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or "")
            if paper_id:
                role_rows_by_paper.setdefault(paper_id, []).append(row)

    resolver = MinimalTreeResolver(load_child_to_parents(taxonomy_edges))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
    )
    device = torch.device("cpu")
    projection_model = load_model(checkpoint, assigner.input_dim, device)
    init_seconds = time.perf_counter() - init_started
    rss_after_init = process.memory_info().rss

    fieldnames = [
        "paper_index",
        "paper_id",
        "node_count",
        "team_size",
        "edge_count",
        "combination_count",
        "valid_node_expert_pairs",
        "nodes_with_any_gold_candidate",
        "scoring_ms",
        "dp_ms",
        "teacher_ms",
        "memory_pass_ms",
        "dp_python_peak_mb",
        "dp_root_state_count",
        "dp_state_count_total",
        "dp_state_count_max_node",
        "best_j",
        "cut_count",
        "v_bin",
        "a_bin",
        "skip_reason",
    ]
    completed_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    with rows_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for offset, (paper_index, task) in enumerate(indexed_tasks):
            task_started = time.perf_counter()
            role_rows = role_rows_by_paper.get(task.paper_id, [])
            nodes, edges, _ = tree_nodes_and_edges(role_rows)
            combination_count = (
                math.comb(len(edges), len(task.author_ids) - 1)
                if 0 <= len(task.author_ids) - 1 <= len(edges)
                else 0
            )
            skip_reason = ""
            scoring_ms = 0.0
            dp_ms = 0.0
            memory_pass_ms = 0.0
            dp_python_peak_mb = 0.0
            valid_pairs = 0
            nodes_with_candidate = 0
            best_j = -math.inf
            cut_count = 0
            root_states = 0
            total_states = 0
            max_node_states = 0

            if args.max_team_size > 0 and len(task.author_ids) > args.max_team_size:
                skip_reason = "team_size_above_profile_cap"
            elif not nodes:
                skip_reason = "missing_role_rows"
            elif len(edges) != max(0, len(nodes) - 1):
                skip_reason = "role_edges_do_not_form_tree"
            elif len(task.author_ids) > len(nodes):
                skip_reason = "team_larger_than_node_count"
            else:
                score_started = time.perf_counter()
                scores, valid_counts = task_node_expert_scores(
                    task,
                    assigner,
                    projection_model=projection_model,
                    device=device,
                )
                scoring_ms = 1000.0 * (time.perf_counter() - score_started)
                valid_pairs = len(scores)
                nodes_with_candidate = sum(
                    1 for count in valid_counts.values() if count > 0
                )

                dp_started = time.perf_counter()
                dp = exact_owner_dp_teacher_labels(
                    nodes,
                    edges,
                    task.author_ids,
                    scores,
                    region_score_mode="mean_all",
                )
                dp_ms = 1000.0 * (time.perf_counter() - dp_started)
                best_j = dp.best_j
                cut_count = len(dp.cut_edges)
                root_states = dp.root_state_count
                total_states = dp.state_count_total
                max_node_states = dp.state_count_max_node
                if best_j == -math.inf:
                    skip_reason = "all_cuts_invalid"

                if not args.skip_memory_pass and not skip_reason:
                    expected = (
                        dp.best_j,
                        dp.root_state_count,
                        dp.state_count_total,
                        dp.state_count_max_node,
                    )
                    del dp
                    tracemalloc.start()
                    tracemalloc.reset_peak()
                    memory_started = time.perf_counter()
                    memory_dp = exact_owner_dp_teacher_labels(
                        nodes,
                        edges,
                        task.author_ids,
                        scores,
                        region_score_mode="mean_all",
                    )
                    memory_pass_ms = 1000.0 * (
                        time.perf_counter() - memory_started
                    )
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    dp_python_peak_mb = peak_bytes / (1024.0 * 1024.0)
                    observed = (
                        memory_dp.best_j,
                        memory_dp.root_state_count,
                        memory_dp.state_count_total,
                        memory_dp.state_count_max_node,
                    )
                    if observed != expected:
                        raise AssertionError(
                            f"Memory pass changed DP result for {task.paper_id}: "
                            f"expected={expected} observed={observed}"
                        )

            teacher_ms = 1000.0 * (time.perf_counter() - task_started)
            v_bin = "le10" if len(nodes) <= 10 else "11to20" if len(nodes) <= 20 else "gt20"
            a_bin = "3" if len(task.author_ids) == 3 else "4" if len(task.author_ids) == 4 else "ge5"
            row: dict[str, object] = {
                "paper_index": paper_index,
                "paper_id": task.paper_id,
                "node_count": len(nodes),
                "team_size": len(task.author_ids),
                "edge_count": len(edges),
                "combination_count": combination_count,
                "valid_node_expert_pairs": valid_pairs,
                "nodes_with_any_gold_candidate": nodes_with_candidate,
                "scoring_ms": f"{scoring_ms:.6f}",
                "dp_ms": f"{dp_ms:.6f}",
                "teacher_ms": f"{teacher_ms:.6f}",
                "memory_pass_ms": f"{memory_pass_ms:.6f}",
                "dp_python_peak_mb": f"{dp_python_peak_mb:.6f}",
                "dp_root_state_count": root_states,
                "dp_state_count_total": total_states,
                "dp_state_count_max_node": max_node_states,
                "best_j": "" if best_j == -math.inf else f"{best_j:.12g}",
                "cut_count": cut_count,
                "v_bin": v_bin,
                "a_bin": a_bin,
                "skip_reason": skip_reason,
            }
            writer.writerow(row)
            handle.flush()
            if skip_reason:
                skipped_rows.append(row)
            else:
                completed_rows.append(row)

            processed = offset + 1
            if args.progress_every > 0 and (
                processed == 1
                or processed % args.progress_every == 0
                or processed == len(tasks)
            ):
                print(
                    json.dumps(
                        {
                            "processed": processed,
                            "tasks": len(tasks),
                            "paper_id": task.paper_id,
                            "V": len(nodes),
                            "A": len(task.author_ids),
                            "dp_ms": round(dp_ms, 3),
                            "states": total_states,
                            "python_peak_mb": round(dp_python_peak_mb, 3),
                            "skip_reason": skip_reason,
                        }
                    ),
                    flush=True,
                )

    peak_rss_bytes = sampler.stop()
    profile_wall_seconds = time.perf_counter() - wall_started
    timed_teacher_seconds = sum(
        float(row["scoring_ms"]) + float(row["dp_ms"])
        for row in completed_rows
    ) / 1000.0
    estimated_production_seconds = init_seconds + timed_teacher_seconds

    summary = {
        "protocol": {
            "sample_jsonl": str(sample_jsonl),
            "checkpoint": str(checkpoint),
            "checkpoint_exists": checkpoint.exists(),
            "device": "cpu",
            "node_weight_mode": "max_weighted",
            "region_score_mode": "mean_all",
            "max_team_size": args.max_team_size,
            "timing": (
                "dp_ms is a first DP pass without tracemalloc; teacher_ms includes "
                "the optional second memory-profiling pass"
            ),
            "memory": (
                "overall peak is process RSS; per-task dp_python_peak_mb is the "
                "tracemalloc Python-heap peak of an isolated second DP call"
            ),
        },
        "hardware_software": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "physical_cpu_cores": psutil.cpu_count(logical=False),
            "logical_cpu_cores": psutil.cpu_count(logical=True),
            "total_ram_gb": psutil.virtual_memory().total / (1024.0**3),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "tasks": {
            "requested": len(tasks),
            "completed": len(completed_rows),
            "skipped": len(skipped_rows),
            "skip_reasons": {
                reason: sum(1 for row in skipped_rows if row["skip_reason"] == reason)
                for reason in sorted({str(row["skip_reason"]) for row in skipped_rows})
            },
        },
        "runtime_memory": {
            "initialization_seconds": init_seconds,
            "profile_wall_seconds_including_memory_pass": profile_wall_seconds,
            "estimated_unprofiled_seconds": estimated_production_seconds,
            "rss_at_process_start_mb": rss_at_start / (1024.0**2),
            "rss_after_initialization_mb": rss_after_init / (1024.0**2),
            "peak_process_rss_mb": peak_rss_bytes / (1024.0**2),
            "scoring_ms": describe(
                [float(row["scoring_ms"]) for row in completed_rows]
            ),
            "dp_ms": describe([float(row["dp_ms"]) for row in completed_rows]),
            "dp_python_peak_mb": describe(
                [float(row["dp_python_peak_mb"]) for row in completed_rows]
            ),
        },
        "states": {
            "total_surviving": describe(
                [float(row["dp_state_count_total"]) for row in completed_rows]
            ),
            "root_surviving": describe(
                [float(row["dp_root_state_count"]) for row in completed_rows]
            ),
            "max_node_frontier": describe(
                [float(row["dp_state_count_max_node"]) for row in completed_rows]
            ),
        },
        "by_v_bin": grouped_summary(completed_rows, "v_bin"),
        "by_a_bin": grouped_summary(completed_rows, "a_bin"),
        "largest_cases": {
            "max_v": max(completed_rows, key=lambda row: int(row["node_count"])),
            "max_a": max(completed_rows, key=lambda row: int(row["team_size"])),
            "max_dp_ms": max(completed_rows, key=lambda row: float(row["dp_ms"])),
            "max_states": max(
                completed_rows,
                key=lambda row: int(row["dp_state_count_total"]),
            ),
            "max_python_peak_mb": max(
                completed_rows,
                key=lambda row: float(row["dp_python_peak_mb"]),
            ),
        },
        "per_task_tsv": str(rows_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
