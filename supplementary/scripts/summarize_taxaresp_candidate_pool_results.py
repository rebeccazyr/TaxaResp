#!/usr/bin/env python3
"""Create the paper-ready TaxaResp candidate-coverage sensitivity table."""

from __future__ import annotations

import csv
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = REPO_ROOT / "outputs/candidate_pool_experiment/taxaresp_results"
OUTPUT = RESULT_ROOT / "taxaresp_candidate_pool_results.tsv"
TASKS = REPO_ROOT / "data/dblp/test_2019_500.jsonl"
POOLS = (
    ("P: label-independent pre-2019 pool", "pre2019_sampled_10k", ""),
    ("G-30%", "gt_coverage_30_10k", "30"),
    ("G-50%", "gt_coverage_50_10k", "50"),
    ("G-70%", "gt_coverage_70_10k", "70"),
    ("G: fully GT-covered pool", "gt_covered_matched_10k", "100"),
)


def one_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def percent(row: dict[str, str], field: str) -> float:
    return 100.0 * float(row[field])


def load_tasks(path: Path) -> list[list[str]]:
    teams: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                teams.append(list(dict.fromkeys(map(str, row["team_author_ids"]))))
    return teams


def load_pool(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {str(row["author_id"]) for row in csv.DictReader(handle, delimiter="\t")}


def main() -> None:
    teams = load_tasks(TASKS)
    unique_gt = {author_id for team in teams for author_id in team}
    output_rows: list[dict[str, object]] = []
    for label, directory, target_coverage in POOLS:
        root = RESULT_ROOT / directory
        candidate_pool = load_pool(
            REPO_ROOT
            / "outputs/candidate_pool_experiment"
            / directory
            / "candidate_pool.tsv"
        )
        covered_gt = candidate_pool & unique_gt
        task_recalls = [
            sum(author_id in candidate_pool for author_id in team) / len(team)
            for team in teams
        ]
        exact = one_row(root / "metrics_summary.tsv")
        embed = one_row(root / "embed_soft_f1/primary_metrics.tsv")
        cite = one_row(root / "citegraph_soft_f1/primary_metrics.tsv")
        if int(exact["papers"]) != 500:
            raise ValueError(f"{directory} did not evaluate all 500 tasks")
        if int(exact["incomplete_papers"]) or int(exact["incomplete_regions"]):
            raise ValueError(f"{directory} has incomplete predictions")
        if int(embed["missing_prediction_vector_occurrences"]) or int(
            embed["missing_gold_vector_occurrences"]
        ):
            raise ValueError(f"{directory} has missing embedding-soft vectors")
        if int(cite["missing_prediction_block_occurrences"]) or int(
            cite["missing_gold_block_occurrences"]
        ):
            raise ValueError(f"{directory} has missing CiteGraph memberships")

        exact_f1 = percent(exact, "macro_f1_dedup")
        cite_exact_f1 = float(cite["macro_exact_f1_percent"])
        if abs(exact_f1 - cite_exact_f1) > 1e-6:
            raise ValueError(
                f"native exact mismatch for {directory}: {exact_f1} vs {cite_exact_f1}"
            )
        output_rows.append(
            {
                "candidate_pool": label,
                "target_unique_gt_coverage_percent": target_coverage,
                "actual_unique_gt_coverage_percent": f"{100 * len(covered_gt) / len(unique_gt):.2f}",
                "covered_unique_gt_members": len(covered_gt),
                "macro_task_candidate_recall_percent": f"{100 * sum(task_recalls) / len(task_recalls):.2f}",
                "tasks": int(exact["papers"]),
                "candidate_authors": int(exact["candidate_authors"]),
                "f1_at_2_percent": f"{percent(exact, 'macro_f1_at_2'):.1f}",
                "f1_at_5_percent": f"{percent(exact, 'macro_f1_at_5'):.1f}",
                "f1_at_10_percent": f"{percent(exact, 'macro_f1_at_10'):.1f}",
                "native_exact_f1_percent": f"{exact_f1:.1f}",
                "native_embed_soft_f1_percent": (
                    f"{float(embed['macro_embed_soft_f1_percent']):.1f}"
                ),
                "native_citegraph_soft_f1_percent": (
                    f"{float(cite['macro_citegraph_soft_f1_percent']):.1f}"
                ),
                "size_mae": f"{float(exact['size_mae']):.2f}",
            }
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(output_rows[0]),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(output_rows)
    print(OUTPUT)
    for row in output_rows:
        print(row)


if __name__ == "__main__":
    main()
