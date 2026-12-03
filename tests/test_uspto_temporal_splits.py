from __future__ import annotations

from collections import Counter
import csv
import sqlite3

import pytest

from src.uspto_temporal_splits import (
    jensen_shannon_divergence,
    pairwise_jsd_stats,
    stratified_partition,
    team_size_bucket,
)
from scripts.build_uspto_role_temporal_splits import export_history_collaborations


def test_jsd_matches_expected_extremes() -> None:
    assert jensen_shannon_divergence(Counter(), Counter({"A": 1})) is None
    assert jensen_shannon_divergence(Counter({"A": 2}), Counter({"A": 3})) == 0.0
    assert jensen_shannon_divergence(
        Counter({"A": 1}), Counter({"B": 1})
    ) == pytest.approx(0.6931471805599453)


def test_pairwise_jsd_ignores_empty_profiles() -> None:
    profiles = {
        "a": Counter({"A": 1}),
        "b": Counter({"B": 1}),
        "c": Counter(),
    }
    mean, minimum, count = pairwise_jsd_stats(["a", "b", "c"], profiles)
    assert mean == pytest.approx(0.6931471805599453)
    assert minimum == pytest.approx(mean)
    assert count == 1


def test_stratified_partitions_are_exact_disjoint_and_reproducible() -> None:
    rows = [
        {"id": index, "team_size": 3 if index < 60 else 4}
        for index in range(100)
    ]
    first = stratified_partition(rows, [50, 20], seed=13)
    second = stratified_partition(rows, [50, 20], seed=13)
    assert [[row["id"] for row in part] for part in first] == [
        [row["id"] for row in part] for part in second
    ]
    assert [len(part) for part in first] == [50, 20]
    assert not ({row["id"] for row in first[0]} & {row["id"] for row in first[1]})
    assert Counter(team_size_bucket(row["team_size"]) for row in first[0]) == {
        "3": 30,
        "4": 20,
    }


def test_history_collaboration_export_includes_full_teams_and_deduplicates(
    tmp_path,
) -> None:
    connection = sqlite3.connect(":memory:")
    connection.executescript(
        """
        CREATE TABLE patents(
            patent_id TEXT PRIMARY KEY,
            patent_date TEXT,
            patent_year INTEGER,
            patent_title TEXT
        );
        CREATE TABLE inventor_edges(
            patent_id TEXT,
            inventor_id TEXT,
            inventor_sequence INTEGER,
            inventor_first TEXT,
            inventor_last TEXT
        );
        """
    )
    connection.executemany(
        "INSERT INTO patents VALUES (?, ?, ?, ?)",
        [
            ("p1", "2010-01-01", 2010, "Team patent"),
            ("p2", "2011-01-01", 2011, "Solo patent"),
        ],
    )
    connection.executemany(
        "INSERT INTO inventor_edges VALUES (?, ?, ?, ?, ?)",
        [
            ("p1", "a", 0, "A", "One"),
            ("p1", "b", 1, "B", "Two"),
            ("p1", "b", 1, "B", "Two"),
            ("p1", "c", 2, "C", "Three"),
            ("p2", "a", 0, "A", "One"),
        ],
    )
    stats = export_history_collaborations(
        connection,
        tmp_path,
        {"p1": {}, "p2": {}},
        {"p1": {"a"}, "p2": {"a"}},
        {"a": "A One"},
    )
    assert stats == {
        "history_patent_teams": 2,
        "history_team_inventor_edges": 4,
        "focal_collaborator_pairs": 2,
        "focal_collaboration_patent_edges": 2,
        "focal_inventors_with_collaborators": 1,
        "focal_inventors_without_collaborators": 0,
    }
    with (tmp_path / "history_patent_teams.tsv").open(newline="") as handle:
        teams = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["team_size"] for row in teams] == ["3", "1"]
    with (tmp_path / "inventor_collaborations.tsv").open(newline="") as handle:
        collaborations = list(csv.DictReader(handle, delimiter="\t"))
    assert [(row["collaborator_id"], row["shared_patent_count"]) for row in collaborations] == [
        ("b", "1"),
        ("c", "1"),
    ]
