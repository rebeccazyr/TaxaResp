#!/usr/bin/env python3
"""Build a leakage-free inventor citation graph from PatentsView citations.

Graph nodes are the inventors in a task/candidate JSONL. Historical patent
teams define inventor membership. A citation from historical patent P to Q
contributes total weight one across the Cartesian product of the *full* P and Q
inventor teams; only pairs whose endpoints are graph nodes are retained.
"""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_validation_author_citation_graph import (  # noqa: E402
    export_directed_edges,
    export_undirected_edges,
    flush_edges,
    load_author_weights,
    load_validation_authors,
    setup_sqlite,
    write_nodes,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tasks-jsonl",
        default="outputs/uspto_role_temporal_splits_with_abstracts/test_2018_500.jsonl",
        help="Task JSONL whose inventor union defines graph nodes.",
    )
    p.add_argument(
        "--history-patent-teams-tsv",
        default=(
            "outputs/uspto_role_temporal_splits_with_abstracts/"
            "history_pre_2018/history_patent_teams.tsv"
        ),
    )
    p.add_argument(
        "--citation-zip",
        default=(
            "data/raw/uspto_patentsview_2024/"
            "g_us_patent_citation.tsv.zip"
        ),
    )
    p.add_argument("--cutoff-year", type=int, default=2018)
    p.add_argument(
        "--out-dir",
        default="outputs/citegraph/uspto_dev2018_pre2018",
    )
    p.add_argument("--include-self-loops", action="store_true")
    p.add_argument("--flush-edge-threshold", type=int, default=1_000_000)
    p.add_argument("--progress-every", type=int, default=10_000_000)
    return p.parse_args()


def split_ids(value: object) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in str(value or "").replace(",", "|").split("|"):
        expert_id = item.strip()
        if expert_id and expert_id not in seen:
            seen.add(expert_id)
            result.append(expert_id)
    return result


def safe_year(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_history_patent_teams(
    path: Path,
    candidate_to_idx: Dict[str, int],
    cutoff_year: int,
) -> tuple[
    Dict[str, Tuple[Tuple[int, ...], int]],
    list[int],
    dict[str, int],
]:
    patent_authors: Dict[str, Tuple[Tuple[int, ...], int]] = {}
    historical_patents_by_author = [0] * len(candidate_to_idx)
    rows = 0
    pre_cutoff_rows = 0
    rows_with_candidates = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"patent_id", "year", "team_inventor_ids"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for row in reader:
            rows += 1
            year = safe_year(row.get("year"))
            if year is None or year >= cutoff_year:
                continue
            pre_cutoff_rows += 1
            patent_id = str(row.get("patent_id") or "").strip()
            full_team = split_ids(row.get("team_inventor_ids"))
            if not patent_id or not full_team:
                continue
            candidate_idxs = tuple(
                candidate_to_idx[inventor_id]
                for inventor_id in full_team
                if inventor_id in candidate_to_idx
            )
            if not candidate_idxs:
                continue
            if patent_id in patent_authors:
                raise ValueError(f"duplicate history patent id in {path}: {patent_id}")
            patent_authors[patent_id] = (candidate_idxs, len(full_team))
            rows_with_candidates += 1
            for idx in candidate_idxs:
                historical_patents_by_author[idx] += 1
    return patent_authors, historical_patents_by_author, {
        "history_team_rows": rows,
        "history_team_rows_pre_cutoff": pre_cutoff_rows,
        "indexed_history_patents_with_candidate_inventors": rows_with_candidates,
    }


def citation_member_name(archive: zipfile.ZipFile) -> str:
    exact = [
        name
        for name in archive.namelist()
        if Path(name).name == "g_us_patent_citation.tsv"
    ]
    if exact:
        return exact[0]
    candidates = [
        name
        for name in archive.namelist()
        if name.lower().endswith((".tsv", ".txt"))
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Could not identify one citation TSV member in ZIP; "
            f"candidates={candidates[:10]}"
        )
    return candidates[0]


def iter_citations_from_zip(
    path: Path,
) -> tuple[str, Iterable[dict[str, str]]]:
    """Return the member name and an iterable kept alive by its generator."""

    archive = zipfile.ZipFile(path)
    member = citation_member_name(archive)

    def rows() -> Iterable[dict[str, str]]:
        import io

        try:
            with archive.open(member, "r") as raw:
                with io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
                    reader = csv.DictReader(text, delimiter="\t")
                    required = {"patent_id", "citation_patent_id"}
                    missing = required - set(reader.fieldnames or [])
                    if missing:
                        raise ValueError(
                            f"{path}:{member} is missing columns: {sorted(missing)}; "
                            f"found={reader.fieldnames}"
                        )
                    yield from reader
        finally:
            archive.close()

    return member, rows()


def write_summary(path: Path, rows: Sequence[tuple[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["metric", "value"])
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    tasks_path = Path(args.tasks_jsonl)
    history_path = Path(args.history_patent_teams_tsv)
    citation_zip = Path(args.citation_zip)
    out_dir = Path(args.out_dir)
    for path in (tasks_path, history_path, citation_zip):
        if not path.exists():
            raise FileNotFoundError(path)
    out_dir.mkdir(parents=True, exist_ok=True)

    inventor_ids, display_names, task_patents_by_inventor, task_count = (
        load_validation_authors(tasks_path)
    )
    inventor_to_idx = {
        inventor_id: idx for idx, inventor_id in enumerate(inventor_ids)
    }
    patent_authors, history_counts, history_stats = load_history_patent_teams(
        history_path,
        inventor_to_idx,
        args.cutoff_year,
    )
    print(
        f"tasks={task_count:,} candidate_inventors={len(inventor_ids):,} "
        f"indexed_history_patents={len(patent_authors):,}",
        flush=True,
    )

    sqlite_path = out_dir / "graph.sqlite"
    conn = setup_sqlite(sqlite_path)
    edge_buffer: Dict[Tuple[int, int], float] = {}
    citation_member, citation_rows = iter_citations_from_zip(citation_zip)
    scanned = 0
    resolved_patent_citations = 0
    expanded_inventor_events = 0
    expanded_inventor_weight = 0.0
    for row in citation_rows:
        scanned += 1
        if args.progress_every > 0 and scanned % args.progress_every == 0:
            print(
                f"citation_progress rows={scanned:,} "
                f"resolved={resolved_patent_citations:,} "
                f"edges_buffered={len(edge_buffer):,}",
                flush=True,
            )
        src_patent_id = str(row.get("patent_id") or "").strip()
        dst_patent_id = str(row.get("citation_patent_id") or "").strip()
        src_record = patent_authors.get(src_patent_id)
        dst_record = patent_authors.get(dst_patent_id)
        if src_record is None or dst_record is None:
            continue
        src_idxs, src_full_team_size = src_record
        dst_idxs, dst_full_team_size = dst_record
        resolved_patent_citations += 1
        increment = 1.0 / (src_full_team_size * dst_full_team_size)
        for src in src_idxs:
            for dst in dst_idxs:
                if src == dst and not args.include_self_loops:
                    continue
                edge_buffer[(src, dst)] = edge_buffer.get((src, dst), 0.0) + increment
                expanded_inventor_events += 1
                expanded_inventor_weight += increment
        if len(edge_buffer) >= args.flush_edge_threshold:
            flush_edges(conn, edge_buffer)
    flush_edges(conn, edge_buffer)

    directed_path = out_dir / "edges_directed.tsv"
    undirected_path = out_dir / "edges_undirected.tsv"
    nodes_path = out_dir / "nodes.tsv"
    directed_edges, directed_weight = export_directed_edges(
        conn,
        directed_path,
        inventor_ids,
    )
    undirected_edges, undirected_weight = export_undirected_edges(
        conn,
        undirected_path,
        inventor_ids,
    )
    out_weights, in_weights = load_author_weights(conn, len(inventor_ids))
    write_nodes(
        nodes_path,
        inventor_ids,
        display_names,
        task_patents_by_inventor,
        history_counts,
        out_weights,
        in_weights,
    )
    conn.close()

    summary_path = out_dir / "_summary.tsv"
    write_summary(
        summary_path,
        [
            ("dataset", "USPTO"),
            ("tasks_jsonl", tasks_path),
            ("history_patent_teams_tsv", history_path),
            ("citation_zip", citation_zip),
            ("citation_zip_member", citation_member),
            ("cutoff_year", args.cutoff_year),
            ("include_self_loops", int(args.include_self_loops)),
            ("edge_weighting", "full_team_cartesian_normalized"),
            ("tasks", task_count),
            ("candidate_inventors", len(inventor_ids)),
            *history_stats.items(),
            ("citation_rows_scanned", scanned),
            ("resolved_pre_cutoff_patent_citations", resolved_patent_citations),
            ("expanded_inventor_citation_events", expanded_inventor_events),
            ("expanded_inventor_citation_weight", f"{expanded_inventor_weight:.12g}"),
            ("directed_edges", directed_edges),
            ("directed_weight_sum", f"{directed_weight:.12g}"),
            ("undirected_edges", undirected_edges),
            ("undirected_weight_sum", f"{undirected_weight:.12g}"),
        ],
    )
    print(
        f"directed_edges={directed_edges:,} undirected_edges={undirected_edges:,} "
        f"resolved_patent_citations={resolved_patent_citations:,}",
        flush=True,
    )
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
