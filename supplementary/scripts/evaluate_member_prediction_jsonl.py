#!/usr/bin/env python3
"""Evaluate ranked ``predicted_members`` JSONL files with the paper metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KDD_ROOT = REPO_ROOT
EXPERIMENT_ROOT = REPO_ROOT / "outputs/candidate_pool_experiment"
DEFAULT_TASKS = (
    DEFAULT_KDD_ROOT
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/"
    "test_500.jsonl"
)
DEFAULT_AUTHOR_HISTORY = (
    EXPERIMENT_ROOT / "soft_metric_inputs/author_history_papers_union.tsv"
)
DEFAULT_EMBEDDING_ROOT = (
    EXPERIMENT_ROOT / "history_embeddings_openai_union"
)
DEFAULT_MEMBERSHIP = (
    EXPERIMENT_ROOT
    / "soft_metric_inputs/shared_citegraph_louvain_r1p5/best_membership.tsv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="LABEL=JSONL; may be repeated.",
    )
    parser.add_argument("--kdd-root", type=Path, default=DEFAULT_KDD_ROOT)
    parser.add_argument("--tasks-jsonl", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--author-history", type=Path, default=DEFAULT_AUTHOR_HISTORY)
    parser.add_argument(
        "--embedding-ids",
        type=Path,
        default=DEFAULT_EMBEDDING_ROOT / "history_paper_embedding_ids.tsv",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_EMBEDDING_ROOT / "history_paper_embeddings.npy",
    )
    parser.add_argument("--citegraph-membership", type=Path, default=DEFAULT_MEMBERSHIP)
    parser.add_argument("--embedding-distance-threshold", type=float, default=0.3065)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_ROOT / "external_member_prediction_metrics",
    )
    return parser.parse_args()


def parse_prediction_specs(values: list[str]) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for value in values:
        label, separator, raw_path = value.partition("=")
        if not separator or not label.strip() or not raw_path.strip():
            raise ValueError(f"prediction must be LABEL=JSONL: {value!r}")
        label = label.strip()
        if label in labels:
            raise ValueError(f"duplicate prediction label: {label}")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        labels.add(label)
        result.append((label, path))
    return result


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def fixed_k_exact_metrics(predictions: list[str], gold: list[str], k: int) -> dict[str, float | int]:
    top_ids = set(predictions[:k])
    gold_ids = set(gold)
    hits = len(top_ids & gold_ids)
    precision = hits / k
    recall = hits / len(gold_ids) if gold_ids else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"hits": hits, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    args = parse_args()
    specs = parse_prediction_specs(args.prediction)
    kdd_root = args.kdd_root.resolve()
    sys.path.insert(0, str(kdd_root))
    from src.citegraph_soft_f1 import evaluate_task as evaluate_citegraph
    from src.citegraph_soft_f1 import load_membership
    from src.embed_soft_f1 import build_expert_mean_embeddings, dedupe, evaluate_task
    from src.embed_soft_f1 import load_gold_teams

    paper_order, gold_by_paper = load_gold_teams(args.tasks_jsonl.resolve())
    canonical_ids = set(paper_order)
    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]]]] = {}
    needed_experts = {
        author_id for team in gold_by_paper.values() for author_id in team
    }
    audit_files: list[dict[str, object]] = []

    for label, path in specs:
        rows = load_jsonl(path)
        by_paper: dict[str, dict[str, Any]] = {}
        prediction_lengths: dict[int, int] = {}
        ground_truth_mismatches = 0
        duplicate_prediction_tasks = 0
        invalid_rank_tasks = 0
        source_pool_labels: set[str] = set()
        for row in rows:
            paper_id = str(row.get("paper_id") or row.get("id") or "").strip()
            if not paper_id or paper_id in by_paper:
                raise ValueError(f"{path}: empty or duplicate paper ID {paper_id!r}")
            members = row.get("predicted_members")
            if not isinstance(members, list):
                raise ValueError(f"{path}: {paper_id} lacks predicted_members")
            predictions = dedupe(
                str(member.get("author_id") or "").strip()
                for member in members
                if isinstance(member, dict)
            )
            raw_prediction_count = sum(isinstance(member, dict) for member in members)
            duplicate_prediction_tasks += int(len(predictions) != raw_prediction_count)
            expected_ranks = list(range(1, raw_prediction_count + 1))
            actual_ranks = [
                member.get("rank") for member in members if isinstance(member, dict)
            ]
            invalid_rank_tasks += int(actual_ranks != expected_ranks)
            prediction_lengths[len(predictions)] = prediction_lengths.get(len(predictions), 0) + 1
            source_gold = dedupe(row.get("ground_truth_author_ids") or [])
            if paper_id in gold_by_paper and set(source_gold) != set(gold_by_paper[paper_id]):
                ground_truth_mismatches += 1
            pool_label = str(row.get("pool") or "").strip()
            if pool_label:
                source_pool_labels.add(pool_label)
            row = dict(row)
            row["_predictions"] = predictions
            by_paper[paper_id] = row
            needed_experts.update(predictions)
        missing = canonical_ids - set(by_paper)
        extra = set(by_paper) - canonical_ids
        if missing or extra or ground_truth_mismatches:
            raise ValueError(
                f"{path}: missing={len(missing)}, extra={len(extra)}, "
                f"ground_truth_mismatches={ground_truth_mismatches}"
            )
        loaded[label] = (path, by_paper)
        audit_files.append(
            {
                "label": label,
                "prediction_file": str(path),
                "rows": len(rows),
                "unique_tasks": len(by_paper),
                "missing_tasks": len(missing),
                "extra_tasks": len(extra),
                "ground_truth_mismatches": ground_truth_mismatches,
                "duplicate_prediction_tasks": duplicate_prediction_tasks,
                "invalid_rank_tasks": invalid_rank_tasks,
                "prediction_length_counts": dict(sorted(prediction_lengths.items())),
                "source_pool_labels": sorted(source_pool_labels),
            }
        )

    vectors, embedding_audit = build_expert_mean_embeddings(
        args.author_history.resolve(),
        args.embedding_ids.resolve(),
        args.embeddings.resolve(),
        needed_experts,
    )
    membership = load_membership(args.citegraph_membership.resolve())

    summary_rows: list[dict[str, object]] = []
    task_rows: list[dict[str, object]] = []
    for label, (path, by_paper) in loaded.items():
        label_task_rows: list[dict[str, object]] = []
        for paper_id in paper_order:
            predictions = list(by_paper[paper_id]["_predictions"])
            gold = gold_by_paper[paper_id]
            embed = evaluate_task(
                predictions,
                gold,
                vectors,
                args.embedding_distance_threshold,
            )
            cite = evaluate_citegraph(predictions, gold, membership)
            if abs(float(embed["exact_f1"]) - float(cite["exact_f1"])) > 1e-12:
                raise AssertionError(f"exact metric disagreement for {label}/{paper_id}")
            cutoffs = {k: fixed_k_exact_metrics(predictions, gold, k) for k in (2, 5, 10)}
            task_row: dict[str, object] = {
                "label": label,
                "prediction_file": str(path),
                "paper_id": paper_id,
                "prediction_count": len(predictions),
                "gold_count": len(gold),
                "f1_at_2": cutoffs[2]["f1"],
                "f1_at_5": cutoffs[5]["f1"],
                "f1_at_10": cutoffs[10]["f1"],
                "exact_f1": embed["exact_f1"],
                "embed_soft_f1": embed["embed_soft_f1"],
                "citegraph_soft_f1": cite["citegraph_soft_f1"],
                "missing_prediction_vectors": embed["missing_prediction_vector_count"],
                "missing_gold_vectors": embed["missing_gold_vector_count"],
                "missing_prediction_blocks": cite["missing_prediction_block_count"],
                "missing_gold_blocks": cite["missing_gold_block_count"],
            }
            label_task_rows.append(task_row)
            task_rows.append(task_row)

        def macro(field: str) -> float:
            return 100.0 * fmean(float(row[field]) for row in label_task_rows)

        summary_rows.append(
            {
                "label": label,
                "prediction_file": str(path),
                "tasks": len(label_task_rows),
                "total_predictions": sum(int(row["prediction_count"]) for row in label_task_rows),
                "mean_prediction_count": fmean(
                    int(row["prediction_count"]) for row in label_task_rows
                ),
                "f1_at_2_percent": macro("f1_at_2"),
                "f1_at_5_percent": macro("f1_at_5"),
                "f1_at_10_percent": macro("f1_at_10"),
                "exact_f1_percent": macro("exact_f1"),
                "embed_soft_f1_percent": macro("embed_soft_f1"),
                "citegraph_soft_f1_percent": macro("citegraph_soft_f1"),
                "missing_prediction_vector_occurrences": sum(
                    int(row["missing_prediction_vectors"]) for row in label_task_rows
                ),
                "missing_gold_vector_occurrences": sum(
                    int(row["missing_gold_vectors"]) for row in label_task_rows
                ),
                "missing_prediction_block_occurrences": sum(
                    int(row["missing_prediction_blocks"]) for row in label_task_rows
                ),
                "missing_gold_block_occurrences": sum(
                    int(row["missing_gold_blocks"]) for row in label_task_rows
                ),
            }
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(output_dir / "summary.tsv", summary_rows)
    write_tsv(output_dir / "per_task_metrics.tsv", task_rows)
    audit = {
        "metric_protocol": {
            "f1_at_k": "macro task F1 with precision denominator fixed at k",
            "exact_f1": "macro task F1 over all predicted_members",
            "embed_soft_f1": "maximum-cardinality matching; cosine distance <= threshold",
            "embedding_distance_threshold": args.embedding_distance_threshold,
            "citegraph_soft_f1": "maximum-cardinality matching within shared Louvain block",
            "citegraph_membership": str(args.citegraph_membership.resolve()),
        },
        "canonical_tasks": str(args.tasks_jsonl.resolve()),
        "files": audit_files,
        "embedding_audit": embedding_audit,
        "membership_experts": len(membership),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_dir / "summary.tsv")
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
