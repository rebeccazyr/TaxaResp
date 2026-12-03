from __future__ import annotations

import csv
import zipfile

from scripts.build_uspto_inventor_citation_graph import (
    iter_citations_from_zip,
    load_history_patent_teams,
)


def test_history_patent_teams_keep_candidate_subset_and_full_team_size(tmp_path):
    path = tmp_path / "history_patent_teams.tsv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["patent_id", "year", "team_inventor_ids"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerow(
            {
                "patent_id": "p1",
                "year": "2017",
                "team_inventor_ids": "candidate|outside-1|outside-2",
            }
        )
        writer.writerow(
            {
                "patent_id": "future",
                "year": "2018",
                "team_inventor_ids": "candidate",
            }
        )

    patents, counts, stats = load_history_patent_teams(
        path,
        {"candidate": 0},
        cutoff_year=2018,
    )

    assert patents == {"p1": ((0,), 3)}
    assert counts == [1]
    assert stats["history_team_rows"] == 2
    assert stats["history_team_rows_pre_cutoff"] == 1


def test_iter_citations_from_zip_reads_patentsview_columns(tmp_path):
    tsv = tmp_path / "g_us_patent_citation.tsv"
    tsv.write_text(
        "patent_id\tcitation_sequence\tcitation_patent_id\n"
        "p1\t0\tp2\n",
        encoding="utf-8",
    )
    archive_path = tmp_path / "citations.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(tsv, arcname=tsv.name)

    member, rows = iter_citations_from_zip(archive_path)

    assert member == "g_us_patent_citation.tsv"
    assert list(rows) == [
        {
            "patent_id": "p1",
            "citation_sequence": "0",
            "citation_patent_id": "p2",
        }
    ]
