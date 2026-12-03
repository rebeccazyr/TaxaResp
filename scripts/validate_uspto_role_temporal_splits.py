#!/usr/bin/env python3
"""Validate sizes, temporal leakage constraints, filters, and history coverage."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="outputs/uspto_role_temporal_splits")
    parser.add_argument("--min-history", type=int, default=5)
    parser.add_argument("--min-jsd", type=float, default=0.03186)
    parser.add_argument("--min-cpc-groups", type=int, default=2)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def validate_split(
    path: Path,
    expected_size: int,
    expected_year: int,
    expected_cutoff: int,
    min_history: int,
    min_jsd: float,
    min_cpc_groups: int,
) -> tuple[dict[str, object], set[str], set[str]]:
    patent_ids: set[str] = set()
    inventor_ids: set[str] = set()
    team_sizes: list[int] = []
    minimum_observed_history = 10**18
    minimum_observed_jsd = float("inf")
    minimum_observed_cpc = 10**18
    for row_number, row in enumerate(iter_jsonl(path), 1):
        patent_id = str(row["patent_id"])
        assert patent_id == str(row["paper_id"]), (path, row_number, patent_id)
        assert patent_id not in patent_ids, (path, "duplicate patent", patent_id)
        patent_ids.add(patent_id)
        assert int(row["year"]) == expected_year, (path, patent_id, row["year"])
        assert int(row["history_cutoff_year"]) == expected_cutoff
        assert str(row["patent_date"]).startswith(f"{expected_year:04d}-")
        members = row["team_members"]
        member_ids = [str(item["inventor_id"]) for item in members]
        assert len(member_ids) == len(set(member_ids)) == int(row["team_size"])
        assert member_ids == [str(value) for value in row["team_inventor_ids"]]
        assert member_ids == [str(value) for value in row["team_author_ids"]]
        inventor_ids.update(member_ids)
        team_sizes.append(len(member_ids))
        groups = row["cpc_groups"]
        group_ids = [str(item["group"]) for item in groups]
        assert len(group_ids) == len(set(group_ids))
        assert [item["name"] for item in row["fos"]] == group_ids
        features = row["filter_features"]
        history = int(features["min_inventor_history_patents_pre_cutoff"])
        jsd = float(features["inventor_jsd_cpc_section_mean"])
        direct_cpc = int(features["direct_cpc_group_count"])
        assert history >= min_history, (path, patent_id, history)
        assert jsd >= min_jsd, (path, patent_id, jsd)
        assert direct_cpc == len(group_ids) and direct_cpc >= min_cpc_groups
        assert float(features["author_jsd_l0_mean"]) == jsd
        assert int(features["high_conf_direct_node_count"]) == direct_cpc
        minimum_observed_history = min(minimum_observed_history, history)
        minimum_observed_jsd = min(minimum_observed_jsd, jsd)
        minimum_observed_cpc = min(minimum_observed_cpc, direct_cpc)
    assert len(patent_ids) == expected_size, (path, len(patent_ids), expected_size)
    report = {
        "records": len(patent_ids),
        "unique_inventors": len(inventor_ids),
        "mean_team_size": sum(team_sizes) / len(team_sizes),
        "minimum_team_size": min(team_sizes),
        "minimum_history_patents": minimum_observed_history,
        "minimum_history_section_jsd": minimum_observed_jsd,
        "minimum_direct_cpc_groups": minimum_observed_cpc,
    }
    return report, patent_ids, inventor_ids


def validate_history(
    directory: Path,
    expected_inventors: set[str],
    cutoff_year: int,
    min_history: int,
) -> dict[str, object]:
    mapping_path = directory / "inventor_history_patents.tsv"
    unique_patents: dict[str, set[str]] = defaultdict(set)
    row_counts: Counter[str] = Counter()
    duplicate_edges = 0
    max_year = -1
    with mapping_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            inventor_id = str(row["inventor_id"])
            assert inventor_id in expected_inventors, (directory, inventor_id)
            year = int(row["year"])
            assert year < cutoff_year, (directory, inventor_id, row["patent_id"], year)
            max_year = max(max_year, year)
            patent_id = str(row["patent_id"])
            row_counts[inventor_id] += 1
            if patent_id in unique_patents[inventor_id]:
                duplicate_edges += 1
            unique_patents[inventor_id].add(patent_id)
    assert set(unique_patents) == expected_inventors
    assert min(len(values) for values in unique_patents.values()) >= min_history
    assert duplicate_edges == 0, (directory, duplicate_edges)

    stated_counts: dict[str, int] = {}
    with (directory / "inventor_history_counts.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            stated_counts[str(row["inventor_id"])] = int(
                row["history_patents_pre_cutoff"]
            )
    assert stated_counts == {key: row_counts[key] for key in stated_counts}
    assert set(stated_counts) == expected_inventors

    focals_by_patent: dict[str, set[str]] = defaultdict(set)
    for focal_id, patent_ids in unique_patents.items():
        for patent_id in patent_ids:
            focals_by_patent[patent_id].add(focal_id)
    seen_team_patents: set[str] = set()
    expected_pair_stats: dict[tuple[str, str], list[int]] = {}
    expected_collaborators: dict[str, set[str]] = defaultdict(set)
    expected_collaborative_patents: Counter[str] = Counter()
    expected_solo_patents: Counter[str] = Counter()
    history_team_inventor_edges = 0
    with (directory / "history_patent_teams.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            patent_id = str(row["patent_id"])
            assert patent_id in focals_by_patent, (directory, patent_id)
            assert patent_id not in seen_team_patents, (directory, patent_id)
            seen_team_patents.add(patent_id)
            year = int(row["year"])
            assert year < cutoff_year, (directory, patent_id, year)
            team_ids = [value for value in row["team_inventor_ids"].split("|") if value]
            assert len(team_ids) == len(set(team_ids)) == int(row["team_size"])
            history_team_inventor_edges += len(team_ids)
            team_set = set(team_ids)
            focal_ids = focals_by_patent[patent_id]
            assert focal_ids <= team_set, (directory, patent_id, focal_ids - team_set)
            for focal_id in focal_ids:
                collaborators = [value for value in team_ids if value != focal_id]
                if not collaborators:
                    expected_solo_patents[focal_id] += 1
                    continue
                expected_collaborative_patents[focal_id] += 1
                for collaborator_id in collaborators:
                    expected_collaborators[focal_id].add(collaborator_id)
                    key = (focal_id, collaborator_id)
                    if key not in expected_pair_stats:
                        expected_pair_stats[key] = [1, year, year]
                    else:
                        stats = expected_pair_stats[key]
                        stats[0] += 1
                        stats[1] = min(stats[1], year)
                        stats[2] = max(stats[2], year)
    assert seen_team_patents == set(focals_by_patent)

    actual_pair_stats: dict[tuple[str, str], list[int]] = {}
    collaboration_patent_edges = 0
    with (directory / "inventor_collaboration_patents.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            focal_id = str(row["focal_inventor_id"])
            collaborator_id = str(row["collaborator_id"])
            patent_id = str(row["patent_id"])
            year = int(row["year"])
            assert focal_id in expected_inventors
            assert focal_id != collaborator_id
            assert patent_id in unique_patents[focal_id]
            assert year < cutoff_year
            key = (focal_id, collaborator_id)
            if key not in actual_pair_stats:
                actual_pair_stats[key] = [1, year, year]
            else:
                stats = actual_pair_stats[key]
                stats[0] += 1
                stats[1] = min(stats[1], year)
                stats[2] = max(stats[2], year)
            collaboration_patent_edges += 1
    assert actual_pair_stats == expected_pair_stats

    aggregated_pair_stats: dict[tuple[str, str], list[int]] = {}
    with (directory / "inventor_collaborations.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (str(row["focal_inventor_id"]), str(row["collaborator_id"]))
            assert key not in aggregated_pair_stats, (directory, key)
            aggregated_pair_stats[key] = [
                int(row["shared_patent_count"]),
                int(row["first_collaboration_year"]),
                int(row["last_collaboration_year"]),
            ]
    assert aggregated_pair_stats == expected_pair_stats

    collaboration_summary: dict[str, tuple[int, int, int, int]] = {}
    with (directory / "inventor_collaboration_summary.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            focal_id = str(row["focal_inventor_id"])
            collaboration_summary[focal_id] = (
                int(row["history_patent_count"]),
                int(row["collaborative_history_patent_count"]),
                int(row["solo_history_patent_count"]),
                int(row["unique_historical_collaborators"]),
            )
    expected_summary = {
        focal_id: (
            row_counts[focal_id],
            expected_collaborative_patents.get(focal_id, 0),
            expected_solo_patents.get(focal_id, 0),
            len(expected_collaborators.get(focal_id, set())),
        )
        for focal_id in expected_inventors
    }
    assert collaboration_summary == expected_summary
    return {
        "inventors": len(expected_inventors),
        "history_edges": sum(row_counts.values()),
        "unique_inventor_patent_edges": sum(len(values) for values in unique_patents.values()),
        "duplicate_inventor_patent_edges": duplicate_edges,
        "minimum_unique_history_patents": min(
            len(values) for values in unique_patents.values()
        ),
        "maximum_history_year": max_year,
        "history_patent_teams": len(seen_team_patents),
        "history_team_inventor_edges": history_team_inventor_edges,
        "focal_collaborator_pairs": len(expected_pair_stats),
        "focal_collaboration_patent_edges": collaboration_patent_edges,
        "focal_inventors_with_collaborators": len(expected_collaborators),
        "focal_inventors_without_collaborators": len(expected_inventors)
        - len(expected_collaborators),
    }


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    specifications = [
        ("train_5000", 5000, 2018, 2018),
        ("test_2018_500", 500, 2018, 2018),
        ("test_2019_500_hist_ge5", 500, 2019, 2019),
    ]
    report: dict[str, object] = {"status": "passed", "splits": {}}
    split_patents: dict[str, set[str]] = {}
    split_inventors: dict[str, set[str]] = {}
    for stem, size, year, cutoff in specifications:
        split_report, patents, inventors = validate_split(
            dataset_dir / f"{stem}.jsonl",
            size,
            year,
            cutoff,
            args.min_history,
            args.min_jsd,
            args.min_cpc_groups,
        )
        report["splits"][stem] = split_report
        split_patents[stem] = patents
        split_inventors[stem] = inventors

    assert not split_patents["train_5000"] & split_patents["test_2018_500"]
    assert not (
        split_patents["train_5000"] | split_patents["test_2018_500"]
    ) & split_patents["test_2019_500_hist_ge5"]
    report["patent_disjoint"] = True
    report["history"] = {
        "pre_2018": validate_history(
            dataset_dir / "history_pre_2018",
            split_inventors["train_5000"] | split_inventors["test_2018_500"],
            2018,
            args.min_history,
        ),
        "pre_2019": validate_history(
            dataset_dir / "history_pre_2019",
            split_inventors["test_2019_500_hist_ge5"],
            2019,
            args.min_history,
        ),
    }
    report_path = dataset_dir / "validation_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"validation_report={report_path}")


if __name__ == "__main__":
    main()
