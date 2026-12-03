from __future__ import annotations

import csv

from src.uspto_teamformation_export import (
    REFERENCE_TASK_KEYS,
    build_cpc_display_names,
    convert_test_record,
    scan_history_cpc,
    summary_row,
)


def test_convert_test_record_matches_reference_schema() -> None:
    raw = {
        "patent_id": "p1",
        "paper_id": "p1",
        "title": "Patent",
        "abstract": "Abstract",
        "year": 2019,
        "venue": "",
        "history_cutoff_year": 2019,
        "team_size": 3,
        "team_members": [
            {"inventor_id": "a", "name": "A"},
            {"inventor_id": "b", "name": "B"},
            {"inventor_id": "c", "name": "C"},
        ],
        "cpc_groups": [{"group": "H01A1/00"}],
        "filter_features": {
            "author_jsd_l0_mean": 0.05,
            "high_conf_direct_node_count": 2,
            "min_inventor_history_patents_pre_cutoff": 5,
            "mean_inventor_history_patents_pre_cutoff": 7,
        },
    }
    converted = convert_test_record(raw, {"H01A1/00": "Readable title"})
    assert list(converted) == REFERENCE_TASK_KEYS
    assert converted["team_members"][0] == {"author_id": "a", "name": "A"}
    assert converted["fos"] == [{"name": "Readable title", "weight": 1.0}]
    assert converted["filter_features"]["min_required_author_history_papers"] == 5
    assert summary_row("test", [converted])["unique_authors"] == 3


def test_display_names_are_readable_and_unique() -> None:
    names, stats = build_cpc_display_names(
        {"A01B1/00", "A01B2/00", "A01B3/00"},
        {"A01B1/00": "Title", "A01B2/00": "Title"},
        {"A01B": "Subclass"},
        {"A01": "Class"},
    )
    assert names["A01B1/00"] == "Title [A01B1/00]"
    assert names["A01B2/00"] == "Title [A01B2/00]"
    assert names["A01B3/00"] == "Subclass [A01B3/00]"
    assert len(set(names.values())) == 3
    assert stats["codes_missing_exact_group_title"] == 1


def test_scan_history_cpc_filters_and_deduplicates(tmp_path) -> None:
    path = tmp_path / "cpc.tsv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", quoting=csv.QUOTE_ALL)
        writer.writerow(
            [
                "patent_id",
                "cpc_sequence",
                "cpc_section",
                "cpc_class",
                "cpc_subclass",
                "cpc_group",
                "cpc_type",
            ]
        )
        writer.writerow(["p1", 0, "A", "A01", "A01B", "A01B1/00", "inventional"])
        writer.writerow(["p1", 1, "A", "A01", "A01B", "A01B1/00", "inventional"])
        writer.writerow(["p1", 2, "A", "A01", "A01B", "A01B2/00", "unknown"])
        writer.writerow(["p2", 0, "B", "B01", "B01C", "B01C1/00", "additional"])
    codes, stats = scan_history_cpc(
        path,
        {"p1", "missing"},
        allowed_types={"inventional", "additional"},
        progress_every=0,
    )
    assert codes == {"p1": {"A01B1/00"}}
    assert stats["duplicate_patent_code_rows"] == 1
    assert stats["history_patents_without_cpc"] == 1
