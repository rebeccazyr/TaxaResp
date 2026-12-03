#!/usr/bin/env python3
"""Export the USPTO 2019 test set in the reference DBLP package schema."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
KDD_ROOT = SCRIPT_DIR.parent
if str(KDD_ROOT) not in sys.path:
    sys.path.insert(0, str(KDD_ROOT))

from src.uspto_abstracts import iter_jsonl  # noqa: E402
from src.uspto_teamformation_export import (  # noqa: E402
    REFERENCE_TASK_KEYS,
    build_cpc_display_names,
    convert_test_record,
    identifier_sort_key,
    load_cpc_titles,
    scan_history_cpc,
    summary_row,
    task_cpc_codes,
    top_fos_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-jsonl",
        default=(
            "outputs/uspto_role_temporal_splits_with_abstracts/"
            "test_2019_500_hist_ge5.jsonl"
        ),
    )
    parser.add_argument(
        "--history-dir",
        default=(
            "outputs/uspto_role_temporal_splits_with_abstracts/history_pre_2019"
        ),
    )
    parser.add_argument("--cpc-current-tsv", default="../data/uspt/cpc_current.tsv")
    parser.add_argument(
        "--cpc-title-tsv",
        default="data/raw/uspto_patentsview_2024/g_cpc_title.tsv",
    )
    parser.add_argument(
        "--out-dir", default="outputs/uspto_teamformationdata_test_2019"
    )
    parser.add_argument("--cutoff-year", type=int, default=2019)
    parser.add_argument("--minimum-history", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--progress-every", type=int, default=5_000_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: str) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value.resolve()
    candidate = (KDD_ROOT / value).resolve()
    if candidate.exists() or not path.startswith("../"):
        return candidate
    return value.resolve()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                handle.write("\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_history_memberships(
    path: Path, cutoff_year: int
) -> tuple[dict[str, str], dict[str, list[str]], dict[str, set[str]]]:
    author_names: dict[str, str] = {}
    author_papers: dict[str, list[str]] = defaultdict(list)
    focal_authors_by_patent: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            author_id = str(row["inventor_id"])
            patent_id = str(row["patent_id"])
            year = int(row["year"])
            if year >= cutoff_year:
                raise ValueError(f"history leakage: patent {patent_id} has year {year}")
            author_names[author_id] = str(row["inventor_name"])
            author_papers[author_id].append(patent_id)
            focal_authors_by_patent[patent_id].add(author_id)
    for author_id, patent_ids in author_papers.items():
        if len(patent_ids) != len(set(patent_ids)):
            raise ValueError(f"duplicate history edge for author {author_id}")
    return author_names, dict(author_papers), dict(focal_authors_by_patent)


def load_history_teams(path: Path) -> dict[str, list[str]]:
    teams: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            patent_id = str(row["patent_id"])
            teams[patent_id] = [
                value for value in str(row["team_inventor_ids"]).split("|") if value
            ]
    return teams


def write_task_files(output_dir: Path, tasks: list[dict]) -> None:
    write_jsonl(output_dir / "test_500.jsonl", tasks)
    (output_dir / "test_500_ids.tsv").write_text(
        "paper_id\n" + "".join(f"{task['paper_id']}\n" for task in tasks),
        encoding="utf-8",
    )
    fieldnames = [
        "split",
        "paper_id",
        "title",
        "year",
        "venue",
        "team_size",
        "team_author_ids",
        "team_author_names",
        "author_jsd_l0_mean",
        "high_conf_direct_node_count",
        "top_fos",
    ]
    with (output_dir / "test_500.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for task in tasks:
            features = task["filter_features"]
            writer.writerow(
                {
                    "split": "test",
                    "paper_id": task["paper_id"],
                    "title": task["title"],
                    "year": task["year"],
                    "venue": task["venue"],
                    "team_size": task["team_size"],
                    "team_author_ids": "|".join(task["team_author_ids"]),
                    "team_author_names": "|".join(task["team_author_names"]),
                    "author_jsd_l0_mean": features["author_jsd_l0_mean"],
                    "high_conf_direct_node_count": features[
                        "high_conf_direct_node_count"
                    ],
                    "top_fos": top_fos_text(task),
                }
            )
    with (output_dir / "summary.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        row = summary_row("test", tasks)
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)


def write_history_files(
    output_dir: Path,
    history_texts: list[dict],
    author_names: dict[str, str],
    author_papers: dict[str, list[str]],
    focal_authors_by_patent: dict[str, set[str]],
    teams: dict[str, list[str]],
    paper_codes: dict[str, set[str]],
    display_names: dict[str, str],
    *,
    cutoff_year: int,
    cpc_scan_stats: dict[str, int],
    source_paths: dict[str, Path],
) -> dict[str, object]:
    history_dir = output_dir / "expert_history_inputs"
    history_dir.mkdir(parents=True, exist_ok=True)

    with (history_dir / "author_history_papers.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["author_id", "author_name", "history_paper_id"],
            delimiter="\t",
        )
        writer.writeheader()
        for author_id in sorted(author_papers):
            for patent_id in sorted(
                author_papers[author_id], key=identifier_sort_key
            ):
                writer.writerow(
                    {
                        "author_id": author_id,
                        "author_name": author_names[author_id],
                        "history_paper_id": patent_id,
                    }
                )

    converted_history: list[dict] = []
    for row in history_texts:
        patent_id = str(row["patent_id"])
        year = int(row["year"])
        if year >= cutoff_year:
            raise ValueError(f"history leakage: patent {patent_id} has year {year}")
        converted_history.append(
            {
                "id": patent_id,
                "paper_id": patent_id,
                "title": str(row.get("title") or ""),
                "abstract": str(row.get("abstract") or ""),
                "text": str(row.get("text") or ""),
                "year": year,
                "matched_smoke_author_ids": sorted(
                    focal_authors_by_patent[patent_id]
                ),
                "all_author_ids": teams[patent_id],
            }
        )
    converted_history.sort(
        key=lambda row: (int(row["year"]), identifier_sort_key(str(row["paper_id"])))
    )
    write_jsonl(history_dir / "history_paper_texts.jsonl", converted_history)

    history_fos_rows = 0
    with (history_dir / "history_paper_fos_weights.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["paper_id", "fos_id", "fos_name", "weight"],
            delimiter="\t",
        )
        writer.writeheader()
        for patent_id in sorted(paper_codes, key=identifier_sort_key):
            for code in sorted(paper_codes[patent_id]):
                writer.writerow(
                    {
                        "paper_id": patent_id,
                        "fos_id": code,
                        "fos_name": display_names[code],
                        "weight": 1.0,
                    }
                )
                history_fos_rows += 1

    history_counts = Counter(
        {author_id: len(patent_ids) for author_id, patent_ids in author_papers.items()}
    )
    missing_text_authors = sorted(
        author_id
        for author_id, patent_ids in author_papers.items()
        if not patent_ids
    )
    summary_rows = [
        ("sample_jsonl", str(output_dir / "test_500.jsonl")),
        ("patent_tsv", str(source_paths["patent_tsv"])),
        ("cpc_current_tsv", str(source_paths["cpc_current_tsv"])),
        ("cpc_title_tsv", str(source_paths["cpc_title_tsv"])),
        ("cutoff_year", cutoff_year),
        ("scanned_records", cpc_scan_stats["source_rows_scanned"]),
        ("smoke_authors", len(author_papers)),
        ("authors_with_text_history", len(author_papers) - len(missing_text_authors)),
        ("authors_missing_text_history", len(missing_text_authors)),
        ("unique_history_papers_with_text", len(converted_history)),
        ("author_history_edges", sum(history_counts.values())),
        ("min_history_per_author", min(history_counts.values())),
        ("max_history_per_author", max(history_counts.values())),
        ("mean_history_per_author", sum(history_counts.values()) / len(history_counts)),
        ("skipped_history_papers_no_text", 0),
        ("unique_history_papers_with_fos", len(paper_codes)),
        ("history_paper_fos_rows", history_fos_rows),
    ]
    with (history_dir / "summary.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        writer.writerows(summary_rows)
    return {
        "authors": len(author_papers),
        "author_history_edges": sum(history_counts.values()),
        "unique_history_papers": len(converted_history),
        "minimum_history_per_author": min(history_counts.values()),
        "maximum_history_per_author": max(history_counts.values()),
        "mean_history_per_author": sum(history_counts.values()) / len(history_counts),
        "history_papers_with_cpc": len(paper_codes),
        "history_paper_fos_rows": history_fos_rows,
        "history_abstracts_nonempty": sum(
            bool(row["abstract"].strip()) for row in converted_history
        ),
        "history_texts_nonempty": sum(
            bool(row["text"].strip()) for row in converted_history
        ),
        "maximum_history_year": max(int(row["year"]) for row in converted_history),
    }


def main() -> None:
    args = parse_args()
    test_path = resolve(args.test_jsonl)
    history_dir = resolve(args.history_dir)
    cpc_current_path = resolve(args.cpc_current_tsv)
    cpc_title_path = resolve(args.cpc_title_tsv)
    output_dir = resolve(args.out_dir)
    required_paths = [test_path, history_dir, cpc_current_path, cpc_title_path]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{output_dir} is not empty; pass --overwrite")

    raw_tasks = list(iter_jsonl(test_path))
    if len(raw_tasks) != 500:
        raise ValueError(f"expected 500 test tasks, found {len(raw_tasks)}")
    task_codes = {code for row in raw_tasks for code in task_cpc_codes(row)}
    test_author_ids = {
        str(member["inventor_id"])
        for row in raw_tasks
        for member in row["team_members"]
    }

    mapping_path = history_dir / "inventor_history_patents.tsv"
    team_path = history_dir / "history_patent_teams.tsv"
    text_path = history_dir / "history_patent_texts.jsonl"
    author_names, author_papers, focal_authors_by_patent = load_history_memberships(
        mapping_path, args.cutoff_year
    )
    if set(author_papers) != test_author_ids:
        raise ValueError(
            f"test/history author mismatch: test={len(test_author_ids)} "
            f"history={len(author_papers)}"
        )
    insufficient_history = {
        author_id: len(patent_ids)
        for author_id, patent_ids in author_papers.items()
        if len(patent_ids) < args.minimum_history
    }
    if insufficient_history:
        raise ValueError(
            f"{len(insufficient_history)} test authors have fewer than "
            f"{args.minimum_history} history patents"
        )
    history_patent_ids = set(focal_authors_by_patent)
    teams = load_history_teams(team_path)
    history_texts = list(iter_jsonl(text_path))
    history_text_ids = {str(row["patent_id"]) for row in history_texts}
    if history_text_ids != history_patent_ids or set(teams) != history_patent_ids:
        raise ValueError("history mapping, text, and team patent IDs do not match")

    group_titles, subclass_titles, class_titles = load_cpc_titles(cpc_title_path)
    scan_started = time.monotonic()

    def show_progress(rows: int, matched: int) -> None:
        print(
            f"cpc_scan rows={rows:,} matched={matched:,} "
            f"elapsed={time.monotonic() - scan_started:.1f}s",
            flush=True,
        )

    paper_codes, cpc_scan_stats = scan_history_cpc(
        cpc_current_path,
        history_patent_ids,
        allowed_types={"inventional", "additional"},
        progress_every=args.progress_every,
        progress_callback=show_progress,
    )
    used_codes = task_codes | {
        code for codes in paper_codes.values() for code in codes
    }
    display_names, title_stats = build_cpc_display_names(
        used_codes, group_titles, subclass_titles, class_titles
    )
    tasks = [
        convert_test_record(
            row, display_names, minimum_history=args.minimum_history
        )
        for row in raw_tasks
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_task_files(output_dir, tasks)
    history_stats = write_history_files(
        output_dir,
        history_texts,
        author_names,
        author_papers,
        focal_authors_by_patent,
        teams,
        paper_codes,
        display_names,
        cutoff_year=args.cutoff_year,
        cpc_scan_stats=cpc_scan_stats,
        source_paths={
            "patent_tsv": resolve("../data/uspt/patent.tsv"),
            "cpc_current_tsv": cpc_current_path,
            "cpc_title_tsv": cpc_title_path,
        },
    )

    root_files = ["test_500.jsonl", "test_500.tsv", "test_500_ids.tsv", "summary.tsv"]
    manifest = {
        "input_jsonl": str(test_path),
        "features_tsv": str(
            resolve("outputs/uspto_role_temporal_splits/test_2019_500_hist_ge5.tsv")
        ),
        "out_dir": str(output_dir),
        "seed": args.seed,
        "train_size": 0,
        "test_size": len(tasks),
        "paper_disjoint": True,
        "author_disjoint": False,
        "team_source": "groundtruth patent inventors exposed as authors",
        "filter": (
            "author_count>=3 AND author_jsd_l0_mean>=0.03186 AND "
            "high_conf_direct_node_count>=2 AND every author pre-2019 history>=5"
        ),
        "files": root_files,
    }
    write_json(output_dir / "manifest.json", manifest)

    test_summary = summary_row("test", tasks)
    validation = {
        "status": "passed",
        "reference_task_fields": REFERENCE_TASK_KEYS,
        "test": test_summary,
        "test_author_ids_equal_history_author_ids": set(author_papers)
        == test_author_ids,
        "history": history_stats,
        "cpc_scan": cpc_scan_stats,
        "cpc_titles": title_stats,
        "task_abstracts_nonempty": sum(bool(task["abstract"]) for task in tasks),
        "history_cutoff_year": args.cutoff_year,
    }
    write_json(output_dir / "validation_report.json", validation)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
    print(f"output_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
