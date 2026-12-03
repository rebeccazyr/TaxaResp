#!/usr/bin/env python3
"""Prepare shared author histories and pool-plus-gold CiteGraph node lists."""

from __future__ import annotations

import csv
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = REPO_ROOT / "outputs/candidate_pool_experiment"
KDD_ROOT = REPO_ROOT
TASKS = (
    KDD_ROOT
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/"
    "test_500.jsonl"
)
POOLS = {
    "pre2019_sampled_10k": (
        EXPERIMENT_ROOT / "pre2019_sampled_10k/candidate_pool.tsv",
        EXPERIMENT_ROOT
        / "pre2019_sampled_10k/pre19_expert_history_inputs/author_history_papers.tsv",
    ),
    "gt_covered_matched_10k": (
        EXPERIMENT_ROOT / "gt_covered_matched_10k/candidate_pool.tsv",
        EXPERIMENT_ROOT
        / "gt_covered_matched_10k/gt_cover_expert_history_inputs/author_history_papers.tsv",
    ),
    "gt_coverage_30_10k": (
        EXPERIMENT_ROOT / "gt_coverage_30_10k/candidate_pool.tsv",
        EXPERIMENT_ROOT
        / "gt_coverage_30_10k/expert_history_inputs/author_history_papers.tsv",
    ),
    "gt_coverage_50_10k": (
        EXPERIMENT_ROOT / "gt_coverage_50_10k/candidate_pool.tsv",
        EXPERIMENT_ROOT
        / "gt_coverage_50_10k/expert_history_inputs/author_history_papers.tsv",
    ),
    "gt_coverage_70_10k": (
        EXPERIMENT_ROOT / "gt_coverage_70_10k/candidate_pool.tsv",
        EXPERIMENT_ROOT
        / "gt_coverage_70_10k/expert_history_inputs/author_history_papers.tsv",
    ),
}
OUTPUT_ROOT = EXPERIMENT_ROOT / "soft_metric_inputs"


def read_tsv_column(path: Path, column: str) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(f"missing {column!r} in {path}")
        values = [str(row.get(column) or "").strip() for row in reader]
    if any(not value for value in values):
        raise ValueError(f"empty {column!r} value in {path}")
    return values


def read_gold_authors(path: Path) -> set[str]:
    authors: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row.get("team_author_ids") or []
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"missing team_author_ids at {path}:{line_number}")
            authors.update(str(value).strip() for value in ids)
    if "" in authors:
        raise ValueError(f"empty gold author ID in {path}")
    return authors


def author_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    gold_authors = read_gold_authors(TASKS)

    history_pairs: set[tuple[str, str]] = set()
    for _, history_path in POOLS.values():
        with history_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"author_id", "history_paper_id"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{history_path} missing columns {sorted(missing)}")
            for row in reader:
                author_id = str(row.get("author_id") or "").strip()
                paper_id = str(row.get("history_paper_id") or "").strip()
                if not author_id or not paper_id:
                    raise ValueError(f"invalid author/history row in {history_path}")
                history_pairs.add((author_id, paper_id))

    union_history = OUTPUT_ROOT / "author_history_papers_union.tsv"
    with union_history.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["author_id", "history_paper_id"])
        writer.writerows(
            sorted(history_pairs, key=lambda row: (author_sort_key(row[0]), row[1]))
        )

    summary: dict[str, object] = {
        "tasks_jsonl": str(TASKS),
        "gold_authors": len(gold_authors),
        "union_author_history_pairs": len(history_pairs),
        "union_author_history_tsv": str(union_history),
        "pools": {},
    }
    all_graph_authors = set(gold_authors)
    for label, (candidate_path, _) in POOLS.items():
        candidate_ids = read_tsv_column(candidate_path, "author_id")
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"duplicate candidate author in {candidate_path}")
        graph_authors = set(candidate_ids) | gold_authors
        all_graph_authors.update(candidate_ids)
        graph_input = OUTPUT_ROOT / label / "candidate_plus_gold_authors.jsonl"
        graph_input.parent.mkdir(parents=True, exist_ok=True)
        with graph_input.open("w", encoding="utf-8") as handle:
            for index, author_id in enumerate(sorted(graph_authors, key=author_sort_key)):
                handle.write(
                    json.dumps(
                        {
                            "paper_id": f"candidate_node_{index}",
                            "team_author_ids": [author_id],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        summary["pools"][label] = {
            "candidate_authors": len(candidate_ids),
            "candidate_gold_overlap": len(set(candidate_ids) & gold_authors),
            "citegraph_authors_candidate_plus_gold": len(graph_authors),
            "citegraph_node_input": str(graph_input),
        }

    shared_graph_input = OUTPUT_ROOT / "all_pools_plus_gold_authors.jsonl"
    with shared_graph_input.open("w", encoding="utf-8") as handle:
        for index, author_id in enumerate(
            sorted(all_graph_authors, key=author_sort_key)
        ):
            handle.write(
                json.dumps(
                    {
                        "paper_id": f"shared_candidate_node_{index}",
                        "team_author_ids": [author_id],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary["shared_citegraph"] = {
        "authors_all_pools_plus_gold": len(all_graph_authors),
        "node_input": str(shared_graph_input),
        "purpose": "one frozen expert relation for apples-to-apples pool comparison",
    }

    summary_path = OUTPUT_ROOT / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
