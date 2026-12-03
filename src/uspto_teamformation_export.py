"""Helpers for exporting USPTO data in the DBLP team-formation package schema."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from src.uspto_abstracts import iter_jsonl, normalize_text


ProgressCallback = Callable[[int, int], None]

REFERENCE_TASK_KEYS = [
    "paper_id",
    "title",
    "abstract",
    "year",
    "venue",
    "team_size",
    "team_members",
    "team_author_ids",
    "team_author_names",
    "fos",
    "filter_features",
    "author_count_bucket",
    "split",
]


def identifier_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def author_count_bucket(count: int) -> str:
    return str(count) if count < 8 else "8+"


def load_cpc_titles(
    path: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Load CPC group, subclass, and class titles from PatentsView."""

    group_titles: dict[str, str] = {}
    subclass_titles: dict[str, str] = {}
    class_titles: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "cpc_group",
            "cpc_group_title",
            "cpc_subclass",
            "cpc_subclass_title",
            "cpc_class",
            "cpc_class_title",
        }
        fields = set(reader.fieldnames or [])
        if not required <= fields:
            raise ValueError(f"{path} is missing CPC title fields: {required - fields}")
        for row in reader:
            group = str(row.get("cpc_group") or "").strip()
            group_title = normalize_text(row.get("cpc_group_title"))
            subclass = str(row.get("cpc_subclass") or "").strip()
            subclass_title = normalize_text(row.get("cpc_subclass_title"))
            class_id = str(row.get("cpc_class") or "").strip()
            class_title = normalize_text(row.get("cpc_class_title"))
            if group and group_title:
                group_titles[group] = group_title
            if subclass and subclass_title:
                subclass_titles[subclass] = subclass_title
            if class_id and class_title:
                class_titles[class_id] = class_title
    return group_titles, subclass_titles, class_titles


def build_cpc_display_names(
    codes: Iterable[str],
    group_titles: dict[str, str],
    subclass_titles: dict[str, str],
    class_titles: dict[str, str],
) -> tuple[dict[str, str], dict[str, int]]:
    """Build readable, unique names while retaining CPC codes as stable IDs."""

    unique_codes = sorted(set(codes))
    base_names: dict[str, str] = {}
    exact_title_missing = 0
    for code in unique_codes:
        if code in group_titles:
            base_names[code] = group_titles[code]
            continue
        exact_title_missing += 1
        subclass = code[:4]
        class_id = code[:3]
        fallback = subclass_titles.get(subclass) or class_titles.get(class_id)
        base_names[code] = fallback or "CPC classification"

    codes_by_name: dict[str, list[str]] = defaultdict(list)
    for code, name in base_names.items():
        codes_by_name[name].append(code)

    display_names: dict[str, str] = {}
    collision_titles = 0
    for name, matching_codes in codes_by_name.items():
        add_code = len(matching_codes) > 1
        if add_code:
            collision_titles += 1
        for code in matching_codes:
            if code not in group_titles:
                add_code = True
            display_names[code] = f"{name} [{code}]" if add_code else name
    return display_names, {
        "used_cpc_codes": len(unique_codes),
        "codes_missing_exact_group_title": exact_title_missing,
        "duplicate_base_title_groups": collision_titles,
    }


def task_cpc_codes(record: dict) -> list[str]:
    codes: list[str] = []
    seen: set[str] = set()
    for item in record.get("cpc_groups") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("group") or "").strip()
        if code and code not in seen:
            seen.add(code)
            codes.append(code)
    if not codes:
        for item in record.get("fos") or []:
            if not isinstance(item, dict):
                continue
            code = str(item.get("name") or "").strip()
            if code and code not in seen:
                seen.add(code)
                codes.append(code)
    return codes


def convert_test_record(
    record: dict,
    display_names: dict[str, str],
    *,
    minimum_history: int = 5,
) -> dict:
    """Convert one native USPTO task to the exact DBLP task field schema."""

    members: list[dict[str, str]] = []
    for member in record.get("team_members") or []:
        if not isinstance(member, dict):
            continue
        author_id = str(
            member.get("author_id") or member.get("inventor_id") or ""
        ).strip()
        if not author_id:
            continue
        members.append({"author_id": author_id, "name": str(member.get("name") or "")})
    author_ids = [member["author_id"] for member in members]
    author_names = [member["name"] for member in members]
    team_size = len(members)
    if team_size != int(record.get("team_size") or 0):
        raise ValueError(f"team-size mismatch for patent {record.get('patent_id')}")

    features = record.get("filter_features") or {}
    converted_features = {
        "author_count": float(team_size),
        "author_jsd_l0_mean": float(features["author_jsd_l0_mean"]),
        "high_conf_direct_node_count": float(
            features["high_conf_direct_node_count"]
        ),
        "min_author_history_papers_pre_cutoff": float(
            features["min_inventor_history_patents_pre_cutoff"]
        ),
        "mean_author_history_papers_pre_cutoff": float(
            features["mean_inventor_history_patents_pre_cutoff"]
        ),
        "history_cutoff_year": int(record["history_cutoff_year"]),
        "min_required_author_history_papers": minimum_history,
    }
    fos = [
        {"name": display_names.get(code, code), "weight": 1.0}
        for code in task_cpc_codes(record)
    ]
    converted = {
        "paper_id": str(record.get("paper_id") or record.get("patent_id") or ""),
        "title": str(record.get("title") or ""),
        "abstract": str(record.get("abstract") or ""),
        "year": int(record["year"]),
        "venue": str(record.get("venue") or ""),
        "team_size": team_size,
        "team_members": members,
        "team_author_ids": author_ids,
        "team_author_names": author_names,
        "fos": fos,
        "filter_features": converted_features,
        "author_count_bucket": author_count_bucket(team_size),
        "split": "test",
    }
    if list(converted) != REFERENCE_TASK_KEYS:
        raise AssertionError("converted task fields do not match the reference schema")
    return converted


def top_fos_text(record: dict, limit: int = 12) -> str:
    return "|".join(
        f"{item['name']}:{float(item['weight']):.5f}"
        for item in record["fos"][:limit]
    )


def summary_row(split: str, records: Sequence[dict]) -> dict[str, object]:
    author_ids = {
        author_id for record in records for author_id in record["team_author_ids"]
    }
    appearances = sum(int(record["team_size"]) for record in records)
    distribution = Counter(record["author_count_bucket"] for record in records)
    return {
        "split": split,
        "papers": len(records),
        "author_appearances": appearances,
        "unique_authors": len(author_ids),
        "mean_authors_per_paper": f"{appearances / len(records):.6f}",
        "author_count_distribution": json.dumps(
            dict(sorted(distribution.items())), sort_keys=True
        ),
    }


def scan_history_cpc(
    path: Path,
    wanted_patent_ids: set[str],
    *,
    allowed_types: set[str],
    progress_every: int = 5_000_000,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Stream PatentsView CPC assignments and retain history-patent codes."""

    paper_codes: dict[str, set[str]] = defaultdict(set)
    rows_scanned = 0
    matched_rows = 0
    duplicate_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        indices = {name: header.index(name) for name in ("patent_id", "cpc_group", "cpc_type")}
        for row in reader:
            rows_scanned += 1
            patent_id = row[indices["patent_id"]].strip()
            if patent_id not in wanted_patent_ids:
                if (
                    progress_callback is not None
                    and progress_every > 0
                    and rows_scanned % progress_every == 0
                ):
                    progress_callback(rows_scanned, matched_rows)
                continue
            cpc_type = row[indices["cpc_type"]].strip().lower()
            if allowed_types and cpc_type not in allowed_types:
                continue
            code = row[indices["cpc_group"]].strip()
            if not code:
                continue
            matched_rows += 1
            if code in paper_codes[patent_id]:
                duplicate_rows += 1
            paper_codes[patent_id].add(code)
            if (
                progress_callback is not None
                and progress_every > 0
                and rows_scanned % progress_every == 0
            ):
                progress_callback(rows_scanned, matched_rows)
    return dict(paper_codes), {
        "source_rows_scanned": rows_scanned,
        "matched_rows": matched_rows,
        "duplicate_patent_code_rows": duplicate_rows,
        "history_patents_requested": len(wanted_patent_ids),
        "history_patents_with_cpc": len(paper_codes),
        "history_patents_without_cpc": len(wanted_patent_ids - paper_codes.keys()),
        "unique_history_patent_cpc_rows": sum(len(values) for values in paper_codes.values()),
    }
