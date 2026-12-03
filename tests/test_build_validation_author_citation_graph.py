import json

from scripts.build_validation_author_citation_graph import (
    candidate_author_record,
    load_validation_authors,
)


def test_load_validation_authors_supports_role_split_records(tmp_path):
    path = tmp_path / "tasks.jsonl"
    rows = [
        {
            "paper_id": "p1",
            "team_author_ids": ["2", "1"],
            "team_author_names": ["Two", "One"],
        },
        {
            "paper_id": "p2",
            "team_members": [
                {"author_id": "2", "author_name": "Two"},
                {"author_id": "3", "author_name": "Three"},
            ],
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    author_ids, names, paper_counts, task_count = load_validation_authors(path)

    assert task_count == 2
    assert author_ids == ["1", "2", "3"]
    assert names == {"1": "One", "2": "Two", "3": "Three"}
    assert paper_counts == {"1": 1, "2": 2, "3": 1}


def test_load_validation_authors_preserves_raw_dblp_records(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "p1",
                "authors": [
                    {"id": "10", "name": "Ten"},
                    {"id": "10", "name": "Duplicate"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    author_ids, names, paper_counts, task_count = load_validation_authors(path)

    assert task_count == 1
    assert author_ids == ["10"]
    assert names == {"10": "Ten"}
    assert paper_counts == {"10": 1}


def test_load_validation_authors_supports_uspto_team_members(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps(
            {
                "paper_id": "p1",
                "team_members": [
                    {"inventor_id": "inv-1", "name": "Inventor One"},
                    {"inventor_id": "inv-2", "name": "Inventor Two"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    author_ids, names, paper_counts, task_count = load_validation_authors(path)

    assert task_count == 1
    assert author_ids == ["inv-1", "inv-2"]
    assert names == {"inv-1": "Inventor One", "inv-2": "Inventor Two"}
    assert paper_counts == {"inv-1": 1, "inv-2": 1}


def test_candidate_author_record_retains_full_team_denominator():
    obj = {
        "authors": [
            {"id": "in-pool"},
            {"id": "outside-1"},
            {"id": "outside-2"},
            {"id": "outside-2"},
        ]
    }

    candidate_indices, full_team_size = candidate_author_record(
        obj,
        {"in-pool": 7},
    )

    assert candidate_indices == (7,)
    assert full_team_size == 3
