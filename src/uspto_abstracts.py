"""Utilities for enriching USPTO JSONL records with PatentsView abstracts."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from pathlib import Path


ProgressCallback = Callable[[int, int], None]


def normalize_text(value: object) -> str:
    """Collapse whitespace so one abstract has a stable single-line form."""

    return " ".join(str(value or "").split())


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield value


def patent_id_from_record(record: dict, path: Path | None = None) -> str:
    patent_id = str(
        record.get("patent_id") or record.get("paper_id") or record.get("id") or ""
    ).strip()
    if not patent_id:
        location = f" in {path}" if path is not None else ""
        raise ValueError(f"record has no patent identifier{location}")
    return patent_id


def collect_requested_patent_ids(
    paths: Iterable[Path],
) -> tuple[set[str], dict[str, dict[str, int]]]:
    """Return the union of requested patent IDs and per-file input counts."""

    requested: set[str] = set()
    file_stats: dict[str, dict[str, int]] = {}
    for path in paths:
        file_ids: set[str] = set()
        records = 0
        for record in iter_jsonl(path):
            patent_id = patent_id_from_record(record, path)
            records += 1
            file_ids.add(patent_id)
            requested.add(patent_id)
        file_stats[str(path)] = {
            "records": records,
            "unique_patent_ids": len(file_ids),
        }
    return requested, file_stats


def scan_selected_abstracts(
    path: Path,
    requested: set[str],
    *,
    progress_every: int = 1_000_000,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, str], dict[str, int]]:
    """Stream a PatentsView TSV and retain only abstracts for requested IDs."""

    selected: dict[str, str] = {}
    rows_scanned = 0
    duplicate_requested_rows = 0
    conflicting_duplicate_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        required_fields = {"patent_id", "patent_abstract"}
        if not required_fields <= fields:
            raise ValueError(
                f"{path} must contain {sorted(required_fields)}; found {sorted(fields)}"
            )
        for row in reader:
            rows_scanned += 1
            patent_id = str(row.get("patent_id") or "").strip()
            if patent_id in requested:
                abstract = normalize_text(row.get("patent_abstract"))
                previous = selected.get(patent_id)
                if patent_id in selected:
                    duplicate_requested_rows += 1
                    if previous != abstract:
                        conflicting_duplicate_rows += 1
                elif patent_id:
                    selected[patent_id] = abstract
            if (
                progress_callback is not None
                and progress_every > 0
                and rows_scanned % progress_every == 0
            ):
                progress_callback(rows_scanned, len(selected))

    nonempty = sum(bool(value) for value in selected.values())
    stats = {
        "source_rows_scanned": rows_scanned,
        "requested_unique_patent_ids": len(requested),
        "matched_unique_patent_ids": len(selected),
        "nonempty_abstracts": nonempty,
        "empty_abstracts": len(selected) - nonempty,
        "missing_from_abstract_table": len(requested - selected.keys()),
        "duplicate_requested_rows": duplicate_requested_rows,
        "conflicting_duplicate_rows": conflicting_duplicate_rows,
    }
    if conflicting_duplicate_rows:
        raise ValueError(
            f"{path} contains {conflicting_duplicate_rows} conflicting duplicate rows"
        )
    return selected, stats


def title_abstract_text(title: object, abstract: object) -> str:
    """Match the DBLP history convention: title followed by abstract."""

    parts = [normalize_text(title), normalize_text(abstract)]
    return "\n".join(part for part in parts if part)


def enrich_jsonl(
    source_path: Path,
    output_path: Path,
    abstracts: dict[str, str],
    *,
    update_text: bool,
    history_cutoff_year: int | None = None,
) -> dict[str, int | float | None]:
    """Write one abstract-enriched JSONL atomically and return validation stats."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    records = 0
    with_abstract = 0
    abstract_characters = 0
    seen: set[str] = set()
    minimum_year: int | None = None
    maximum_year: int | None = None
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            for record in iter_jsonl(source_path):
                patent_id = patent_id_from_record(record, source_path)
                if patent_id in seen:
                    raise ValueError(f"{source_path}: duplicate patent ID {patent_id}")
                seen.add(patent_id)

                year = int(record["year"])
                minimum_year = year if minimum_year is None else min(minimum_year, year)
                maximum_year = year if maximum_year is None else max(maximum_year, year)
                if history_cutoff_year is not None and year >= history_cutoff_year:
                    raise ValueError(
                        f"{source_path}: patent {patent_id} year {year} is not before "
                        f"cutoff {history_cutoff_year}"
                    )

                abstract = abstracts.get(patent_id, "")
                record["abstract"] = abstract
                if update_text:
                    record["text"] = title_abstract_text(record.get("title"), abstract)
                if abstract:
                    with_abstract += 1
                    abstract_characters += len(abstract)
                output.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                output.write("\n")
                records += 1
        temporary_path.replace(output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    return {
        "records": records,
        "unique_patent_ids": len(seen),
        "records_with_abstract": with_abstract,
        "records_without_abstract": records - with_abstract,
        "abstract_coverage": with_abstract / records if records else 0.0,
        "abstract_characters": abstract_characters,
        "minimum_year": minimum_year,
        "maximum_year": maximum_year,
    }
