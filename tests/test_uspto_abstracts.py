from __future__ import annotations

import csv
import json

import pytest

from src.uspto_abstracts import (
    collect_requested_patent_ids,
    enrich_jsonl,
    scan_selected_abstracts,
)


def write_jsonl(path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


def test_scan_and_enrich_selected_abstracts(tmp_path) -> None:
    abstract_path = tmp_path / "abstracts.tsv"
    with abstract_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", quoting=csv.QUOTE_ALL)
        writer.writerow(["patent_id", "patent_abstract"])
        writer.writerow(["p1", "  useful   abstract\nwith whitespace  "])
        writer.writerow(["p2", ""])
        writer.writerow(["unrequested", "ignore me"])

    history_path = tmp_path / "history.jsonl"
    write_jsonl(
        history_path,
        [
            {"id": "p1", "patent_id": "p1", "title": "First", "year": 2017},
            {"id": "p3", "patent_id": "p3", "title": "Third", "year": 2016},
        ],
    )
    task_path = tmp_path / "tasks.jsonl"
    write_jsonl(
        task_path,
        [
            {
                "patent_id": "p2",
                "paper_id": "p2",
                "title": "Second",
                "abstract": "old value",
                "year": 2018,
            }
        ],
    )

    requested, input_stats = collect_requested_patent_ids(
        [history_path, task_path]
    )
    assert requested == {"p1", "p2", "p3"}
    assert input_stats[str(history_path)]["records"] == 2

    abstracts, scan_stats = scan_selected_abstracts(abstract_path, requested)
    assert abstracts == {"p1": "useful abstract with whitespace", "p2": ""}
    assert scan_stats["nonempty_abstracts"] == 1
    assert scan_stats["empty_abstracts"] == 1
    assert scan_stats["missing_from_abstract_table"] == 1

    enriched_history = tmp_path / "out" / "history.jsonl"
    history_stats = enrich_jsonl(
        history_path,
        enriched_history,
        abstracts,
        update_text=True,
        history_cutoff_year=2018,
    )
    rows = [json.loads(line) for line in enriched_history.read_text().splitlines()]
    assert rows[0]["abstract"] == "useful abstract with whitespace"
    assert rows[0]["text"] == "First\nuseful abstract with whitespace"
    assert rows[1]["abstract"] == ""
    assert rows[1]["text"] == "Third"
    assert history_stats["records_with_abstract"] == 1
    assert history_stats["maximum_year"] == 2017

    enriched_tasks = tmp_path / "out" / "tasks.jsonl"
    task_stats = enrich_jsonl(
        task_path, enriched_tasks, abstracts, update_text=False
    )
    task = json.loads(enriched_tasks.read_text())
    assert task["abstract"] == ""
    assert "text" not in task
    assert task_stats["records_without_abstract"] == 1


def test_history_cutoff_is_enforced(tmp_path) -> None:
    source = tmp_path / "history.jsonl"
    write_jsonl(
        source,
        [{"patent_id": "p1", "title": "Leak", "year": 2018}],
    )
    with pytest.raises(ValueError, match="not before cutoff"):
        enrich_jsonl(
            source,
            tmp_path / "out.jsonl",
            {"p1": "abstract"},
            update_text=True,
            history_cutoff_year=2018,
        )
