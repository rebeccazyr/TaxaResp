#!/usr/bin/env python3
"""Prepare USPTO history/CPC inputs consumed by the shared Stage-1 trainer."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_stage1_task_node_role_descriptions import CPC_SECTION_TITLES
from src.stage1_smoke_training import extract_author_ids
from src.uspto_teamformation_export import (
    build_cpc_display_names,
    load_cpc_titles,
    scan_history_cpc,
    task_cpc_codes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-jsonl", required=True)
    parser.add_argument(
        "--inventor-history-tsv",
        default=(
            "outputs/uspto_role_temporal_splits_with_abstracts/"
            "history_pre_2018/inventor_history_patents.tsv"
        ),
    )
    parser.add_argument(
        "--history-embedding-ids-tsv",
        default=(
            "outputs/uspto_role_temporal_splits_with_abstracts/"
            "history_embeddings_openai/history_paper_embedding_ids.tsv"
        ),
    )
    parser.add_argument("--cpc-current-tsv", default="../data/uspt/cpc_current.tsv")
    parser.add_argument(
        "--cpc-title-tsv",
        default="data/raw/uspto_patentsview_2024/g_cpc_title.tsv",
    )
    parser.add_argument("--cutoff-year", type=int, default=2018)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--progress-every", type=int, default=5_000_000)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_embedding_ids(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            str(row.get("id") or "").strip()
            for row in csv.DictReader(handle, delimiter="\t")
            if str(row.get("id") or "").strip()
        }


def node_rows(
    group_codes: set[str],
    display_names: dict[str, str],
    subclass_titles: dict[str, str],
    class_titles: dict[str, str],
) -> list[tuple[str, int, str, str]]:
    rows: dict[str, tuple[int, str]] = {
        "__root__": (4, "Whole patent"),
    }
    for code in sorted(group_codes):
        rows[code] = (0, display_names.get(code, code))
        if len(code) < 4:
            continue
        subclass = code[:4]
        class_id = code[:3]
        section = code[:1]
        rows[f"cpc::subclass::{subclass}"] = (
            1,
            subclass_titles.get(subclass, f"CPC subclass {subclass}"),
        )
        rows[f"cpc::class::{class_id}"] = (
            2,
            class_titles.get(class_id, f"CPC class {class_id}"),
        )
        rows[f"cpc::section::{section}"] = (
            3,
            CPC_SECTION_TITLES.get(section, f"CPC section {section}"),
        )
    return [
        (node_id, level, name.lower(), name)
        for node_id, (level, name) in sorted(rows.items())
    ]


def taxonomy_edges(group_codes: set[str]) -> list[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for code in group_codes:
        if len(code) < 4:
            continue
        subclass = f"cpc::subclass::{code[:4]}"
        class_id = f"cpc::class::{code[:3]}"
        section = f"cpc::section::{code[:1]}"
        edges.add((code, subclass))
        edges.add((subclass, class_id))
        edges.add((class_id, section))
        edges.add((section, "__root__"))
    return sorted(edges)


def main() -> None:
    args = parse_args()
    tasks_path = Path(args.tasks_jsonl)
    inventor_history_path = Path(args.inventor_history_tsv)
    embedding_ids_path = Path(args.history_embedding_ids_tsv)
    cpc_current_path = Path(args.cpc_current_tsv)
    cpc_title_path = Path(args.cpc_title_tsv)
    out_dir = Path(args.out_dir)
    for path in (
        tasks_path,
        inventor_history_path,
        embedding_ids_path,
        cpc_current_path,
        cpc_title_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    candidate_inventors: set[str] = set()
    task_codes: set[str] = set()
    task_count = 0
    for task in iter_jsonl(tasks_path):
        task_count += 1
        candidate_inventors.update(extract_author_ids(task))
        task_codes.update(task_cpc_codes(task))
    if not candidate_inventors or not task_codes:
        raise ValueError("tasks contain no inventors or CPC groups")

    author_names: dict[str, str] = {}
    author_patents: dict[str, list[str]] = defaultdict(list)
    history_patent_ids: set[str] = set()
    with inventor_history_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            inventor_id = str(row.get("inventor_id") or "").strip()
            if inventor_id not in candidate_inventors:
                continue
            patent_id = str(row.get("patent_id") or "").strip()
            year = int(row.get("year") or 0)
            if not patent_id:
                continue
            if year >= args.cutoff_year:
                raise ValueError(
                    f"history leakage: patent {patent_id} has year {year}"
                )
            author_names[inventor_id] = str(row.get("inventor_name") or "")
            author_patents[inventor_id].append(patent_id)
            history_patent_ids.add(patent_id)
    missing_inventors = candidate_inventors - set(author_patents)
    if missing_inventors:
        raise ValueError(
            f"{len(missing_inventors)} task inventors have no pre-cutoff history"
        )
    for inventor_id, patent_ids in author_patents.items():
        if len(patent_ids) != len(set(patent_ids)):
            raise ValueError(f"duplicate history patent for inventor {inventor_id}")

    embedding_ids = load_embedding_ids(embedding_ids_path)
    missing_embeddings = history_patent_ids - embedding_ids
    if missing_embeddings:
        raise ValueError(
            f"{len(missing_embeddings)} selected history patents lack embeddings"
        )

    scan_started = time.monotonic()

    def show_progress(rows: int, matched: int) -> None:
        print(
            f"cpc_scan rows={rows:,} matched={matched:,} "
            f"elapsed={time.monotonic() - scan_started:.1f}s",
            flush=True,
        )

    paper_codes, cpc_stats = scan_history_cpc(
        cpc_current_path,
        history_patent_ids,
        allowed_types={"inventional", "additional"},
        progress_every=args.progress_every,
        progress_callback=show_progress,
    )
    history_codes = {code for codes in paper_codes.values() for code in codes}
    all_codes = task_codes | history_codes
    group_titles, subclass_titles, class_titles = load_cpc_titles(cpc_title_path)
    display_names, title_stats = build_cpc_display_names(
        all_codes,
        group_titles,
        subclass_titles,
        class_titles,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    author_history_out = out_dir / "author_history_papers.tsv"
    with author_history_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["author_id", "author_name", "history_paper_id"])
        for inventor_id in sorted(author_patents):
            for patent_id in sorted(set(author_patents[inventor_id])):
                writer.writerow(
                    [inventor_id, author_names.get(inventor_id, ""), patent_id]
                )

    weights_out = out_dir / "history_paper_fos_weights.tsv"
    weight_rows = 0
    with weights_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["paper_id", "fos_id", "fos_name", "weight"])
        for patent_id in sorted(paper_codes):
            for code in sorted(paper_codes[patent_id]):
                writer.writerow([patent_id, code, display_names[code], 1.0])
                weight_rows += 1

    node_map_out = out_dir / "cpc_node_map.tsv"
    with node_map_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for row in node_rows(
            all_codes,
            display_names,
            subclass_titles,
            class_titles,
        ):
            writer.writerow(row)

    taxonomy_out = out_dir / "cpc_taxonomy_edges.tsv"
    edges = taxonomy_edges(all_codes)
    with taxonomy_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["child_id", "parent_id"])
        writer.writerows(edges)

    authors_without_cpc = {
        inventor_id
        for inventor_id, patent_ids in author_patents.items()
        if not any(patent_id in paper_codes for patent_id in patent_ids)
    }
    summary = {
        "tasks_jsonl": str(tasks_path),
        "tasks": task_count,
        "candidate_inventors": len(candidate_inventors),
        "history_author_edges": sum(len(values) for values in author_patents.values()),
        "unique_history_patents": len(history_patent_ids),
        "history_patents_with_cpc": len(paper_codes),
        "history_paper_cpc_rows": weight_rows,
        "task_cpc_codes": len(task_codes),
        "history_cpc_codes": len(history_codes),
        "all_cpc_codes": len(all_codes),
        "taxonomy_edges": len(edges),
        "authors_without_any_cpc_history": len(authors_without_cpc),
        "history_embedding_ids_tsv": str(embedding_ids_path),
        "history_embedding_id_rows": len(embedding_ids),
        "outputs": {
            "author_history_papers_tsv": str(author_history_out),
            "history_paper_fos_weights_tsv": str(weights_out),
            "cpc_node_map_tsv": str(node_map_out),
            "cpc_taxonomy_edges_tsv": str(taxonomy_out),
        },
        "cpc_scan": cpc_stats,
        "cpc_titles": title_stats,
    }
    summary_out = out_dir / "summary.json"
    summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
