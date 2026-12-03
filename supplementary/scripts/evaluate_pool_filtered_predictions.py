#!/usr/bin/env python3
"""Filter ranked prediction JSONLs to candidate pools and evaluate paper metrics."""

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
DEFAULT_AUTHOR_HISTORY = EXPERIMENT_ROOT / "soft_metric_inputs/author_history_papers_union.tsv"
DEFAULT_EMBEDDING_ROOT = EXPERIMENT_ROOT / "history_embeddings_openai_union"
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
        help="LABEL:PERCENT:JSONL; may be repeated (for example PTF:30:/path/file.jsonl).",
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
        default=EXPERIMENT_ROOT / "pool_filtered_prediction_metrics",
    )
    return parser.parse_args()


def parse_specs(values: list[str]) -> list[tuple[str, int, Path]]:
    specs: list[tuple[str, int, Path]] = []
    seen: set[tuple[str, int]] = set()
    for value in values:
        parts = value.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"prediction must be LABEL:PERCENT:JSONL: {value!r}")
        label, raw_percent, raw_path = parts
        percent = int(raw_percent)
        path = Path(raw_path).expanduser().resolve()
        key = (label, percent)
        if not label or key in seen or percent not in {30, 50, 70} or not path.is_file():
            raise ValueError(f"invalid prediction spec: {value!r}")
        seen.add(key)
        specs.append((label, percent, path))
    return specs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_pool(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if "author_id" not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no author_id column")
        pool = {str(row["author_id"]).strip() for row in reader if row.get("author_id")}
    if len(pool) != 10_000:
        raise ValueError(f"expected a 10,000-author pool at {path}, found {len(pool)}")
    return pool


def fixed_k_f1(predictions: list[str], gold: list[str], k: int) -> float:
    hits = len(set(predictions[:k]) & set(gold))
    precision = hits / k
    recall = hits / len(set(gold)) if gold else 0.0
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def main() -> None:
    args = parse_args()
    specs = parse_specs(args.prediction)
    sys.path.insert(0, str(args.kdd_root.resolve()))
    from src.citegraph_soft_f1 import evaluate_task as evaluate_citegraph
    from src.citegraph_soft_f1 import load_membership
    from src.embed_soft_f1 import build_expert_mean_embeddings, dedupe, evaluate_task
    from src.embed_soft_f1 import load_gold_teams

    paper_order, gold_by_paper = load_gold_teams(args.tasks_jsonl.resolve())
    canonical_ids = set(paper_order)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[dict[str, Any]] = []
    needed_experts = {author for gold in gold_by_paper.values() for author in gold}
    file_audits: list[dict[str, object]] = []

    for method, percent, prediction_path in specs:
        pool_path = (
            EXPERIMENT_ROOT / f"gt_coverage_{percent}_10k/candidate_pool.tsv"
        ).resolve()
        pool = load_pool(pool_path)
        source_rows = read_jsonl(prediction_path)
        by_paper: dict[str, list[str]] = {}
        filtered_rows: list[dict[str, Any]] = []
        ground_truth_mismatches = 0
        raw_count = 0
        filtered_count = 0
        duplicate_predictions_removed = 0

        for source_row in source_rows:
            paper_id = str(source_row.get("paper_id") or source_row.get("id") or "").strip()
            if not paper_id or paper_id in by_paper:
                raise ValueError(f"{prediction_path}: empty or duplicate task ID {paper_id!r}")
            values = source_row.get("predictions")
            if not isinstance(values, list):
                raise ValueError(f"{prediction_path}: {paper_id} lacks predictions list")
            raw_predictions = [str(value).strip() for value in values if str(value).strip()]
            unique_predictions = dedupe(raw_predictions)
            filtered_predictions = [value for value in unique_predictions if value in pool]
            raw_count += len(raw_predictions)
            filtered_count += len(filtered_predictions)
            duplicate_predictions_removed += len(raw_predictions) - len(unique_predictions)
            by_paper[paper_id] = filtered_predictions
            needed_experts.update(filtered_predictions)

            source_gold = dedupe(source_row.get("true_team") or [])
            if paper_id in gold_by_paper and set(source_gold) != set(gold_by_paper[paper_id]):
                ground_truth_mismatches += 1

            filtered_row = dict(source_row)
            filtered_row["predictions"] = filtered_predictions
            filtered_row["prediction_count_before_pool_filter"] = len(raw_predictions)
            filtered_row["prediction_count_after_pool_filter"] = len(filtered_predictions)
            filtered_row["removed_predictions"] = [
                value for value in unique_predictions if value not in pool
            ]
            filtered_row["candidate_pool"] = f"gt-{percent}-10k"
            filtered_rows.append(filtered_row)

        missing_ids = canonical_ids - set(by_paper)
        extra_ids = set(by_paper) - canonical_ids
        if extra_ids or ground_truth_mismatches:
            raise ValueError(
                f"{prediction_path}: extra={len(extra_ids)}, "
                f"ground_truth_mismatches={ground_truth_mismatches}"
            )

        filtered_path = output_dir / f"{method}-gt-{percent}-10k-filtered-predictions.jsonl"
        write_jsonl(filtered_path, filtered_rows)
        loaded.append(
            {
                "method": method,
                "percent": percent,
                "source_path": prediction_path,
                "filtered_path": filtered_path,
                "pool_path": pool_path,
                "pool": pool,
                "by_paper": by_paper,
            }
        )
        file_audits.append(
            {
                "method": method,
                "pool": f"{percent}%",
                "source_prediction_file": str(prediction_path),
                "filtered_prediction_file": str(filtered_path),
                "candidate_pool_file": str(pool_path),
                "candidate_pool_size": len(pool),
                "source_rows": len(source_rows),
                "canonical_tasks": len(paper_order),
                "missing_source_tasks_scored_as_empty": len(missing_ids),
                "extra_source_tasks": len(extra_ids),
                "ground_truth_mismatches": ground_truth_mismatches,
                "raw_prediction_occurrences": raw_count,
                "filtered_prediction_occurrences": filtered_count,
                "removed_prediction_occurrences": raw_count - filtered_count,
                "duplicate_prediction_occurrences_removed": duplicate_predictions_removed,
                "source_tasks_empty_after_filter": sum(not values for values in by_paper.values()),
                "all_filtered_predictions_in_pool": all(
                    value in pool for values in by_paper.values() for value in values
                ),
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
    for item in loaded:
        method = item["method"]
        percent = item["percent"]
        by_paper = item["by_paper"]
        current: list[dict[str, object]] = []
        for paper_id in paper_order:
            predictions = list(by_paper.get(paper_id, []))
            gold = gold_by_paper[paper_id]
            embed = evaluate_task(
                predictions, gold, vectors, args.embedding_distance_threshold
            )
            citegraph = evaluate_citegraph(predictions, gold, membership)
            if abs(float(embed["exact_f1"]) - float(citegraph["exact_f1"])) > 1e-12:
                raise AssertionError(f"exact metric mismatch for {method}/{percent}/{paper_id}")
            row: dict[str, object] = {
                "method": method,
                "pool": f"{percent}%",
                "paper_id": paper_id,
                "prediction_count": len(predictions),
                "gold_count": len(gold),
                "f1_at_2": fixed_k_f1(predictions, gold, 2),
                "f1_at_5": fixed_k_f1(predictions, gold, 5),
                "f1_at_10": fixed_k_f1(predictions, gold, 10),
                "exact_f1": embed["exact_f1"],
                "embed_soft_f1": embed["embed_soft_f1"],
                "citegraph_soft_f1": citegraph["citegraph_soft_f1"],
                "missing_prediction_vectors": embed["missing_prediction_vector_count"],
                "missing_gold_vectors": embed["missing_gold_vector_count"],
                "missing_prediction_blocks": citegraph["missing_prediction_block_count"],
                "missing_gold_blocks": citegraph["missing_gold_block_count"],
            }
            current.append(row)
            task_rows.append(row)

        def macro(field: str) -> float:
            return 100.0 * fmean(float(row[field]) for row in current)

        summary_rows.append(
            {
                "method": method,
                "pool": f"{percent}%",
                "tasks": len(current),
                "source_tasks": len(by_paper),
                "missing_source_tasks_scored_as_empty": len(paper_order) - len(by_paper),
                "filtered_predictions": sum(int(row["prediction_count"]) for row in current),
                "empty_prediction_tasks": sum(int(row["prediction_count"]) == 0 for row in current),
                "f1_at_2_percent": macro("f1_at_2"),
                "f1_at_5_percent": macro("f1_at_5"),
                "f1_at_10_percent": macro("f1_at_10"),
                "exact_f1_percent": macro("exact_f1"),
                "embed_soft_f1_percent": macro("embed_soft_f1"),
                "citegraph_soft_f1_percent": macro("citegraph_soft_f1"),
                "missing_prediction_vector_occurrences": sum(
                    int(row["missing_prediction_vectors"]) for row in current
                ),
                "missing_gold_vector_occurrences": sum(
                    int(row["missing_gold_vectors"]) for row in current
                ),
                "missing_prediction_block_occurrences": sum(
                    int(row["missing_prediction_blocks"]) for row in current
                ),
                "missing_gold_block_occurrences": sum(
                    int(row["missing_gold_blocks"]) for row in current
                ),
                "filtered_prediction_file": str(item["filtered_path"]),
            }
        )

    write_tsv(output_dir / "summary.tsv", summary_rows)
    write_tsv(output_dir / "per_task_metrics.tsv", task_rows)
    audit = {
        "metric_protocol": {
            "aggregation": "macro mean over the canonical 500 test tasks; missing source tasks are empty predictions",
            "pool_filter": "deduplicate predictions, then retain only author IDs in the corresponding 10k pool while preserving rank order",
            "f1_at_k": "exact task F1 after pool filtering, with precision denominator fixed at k",
            "exact_f1": "exact task F1 over the full filtered prediction list",
            "embed_soft_f1": "maximum-cardinality one-to-one matching; cosine distance <= threshold",
            "embedding_distance_threshold": args.embedding_distance_threshold,
            "citegraph_soft_f1": "maximum-cardinality one-to-one matching within a shared Louvain block",
            "citegraph_membership": str(args.citegraph_membership.resolve()),
        },
        "canonical_tasks_file": str(args.tasks_jsonl.resolve()),
        "files": file_audits,
        "embedding_audit": embedding_audit,
        "membership_experts": len(membership),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(output_dir / "summary.tsv")
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
