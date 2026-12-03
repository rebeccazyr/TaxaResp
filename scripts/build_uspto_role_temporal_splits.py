#!/usr/bin/env python3
"""Build DBLP-comparable role-aware temporal datasets from USPTO.

Patent tasks from 2018 form a 5,000-task training split and a paper-disjoint
500-task internal development split.  Patent tasks from 2019 form the formal
500-task temporal test split.  All inventors must have at least five utility
patents strictly before the task year.  CPC groups are task nodes, while
pairwise Jensen-Shannon divergence over inventors' historical CPC-section
profiles supplies the USPTO analogue of DBLP's author-history L0-JSD filter.

The raw PatentsView tables are large.  Patent metadata and inventor edges are
cached in SQLite; CPC is streamed only after a deterministic oversample has
narrowed the working task pool.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
KDD_ROOT = SCRIPT_DIR.parent
if str(KDD_ROOT) not in sys.path:
    sys.path.insert(0, str(KDD_ROOT))

from src.uspto_temporal_splits import (  # noqa: E402
    pairwise_jsd_stats,
    stratified_partition,
    summary_row,
    team_size_bucket,
)


SCHEMA_VERSION = "1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patent-tsv", default="../data/uspt/patent.tsv")
    parser.add_argument("--inventor-tsv", default="../data/uspt/inventor.tsv")
    parser.add_argument("--cpc-tsv", default="../data/uspt/cpc_current.tsv")
    parser.add_argument("--cache-db", default="cache/uspto_temporal_splits.sqlite")
    parser.add_argument("--out-dir", default="outputs/uspto_role_temporal_splits")
    parser.add_argument("--train-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2019)
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--min-team-size", type=int, default=3)
    parser.add_argument("--min-history-patents", type=int, default=5)
    parser.add_argument("--min-direct-cpc-groups", type=int, default=2)
    parser.add_argument(
        "--min-history-section-jsd",
        type=float,
        default=0.03186,
        help="Natural-log pairwise mean JSD threshold; matches the DBLP cutoff.",
    )
    parser.add_argument(
        "--working-pool-2018",
        type=int,
        default=70000,
        help="Deterministic pre-CPC sample of history-qualified 2018 tasks.",
    )
    parser.add_argument(
        "--working-pool-2019",
        type=int,
        default=30000,
        help="Deterministic pre-CPC sample of history-qualified 2019 tasks.",
    )
    parser.add_argument(
        "--cpc-types",
        default="inventional,additional",
        help="Comma-separated CPC relationship types retained as task/history evidence.",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=100000)
    parser.add_argument("--progress-every", type=int, default=1000000)
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild the generated SQLite cache even if it is complete.",
    )
    parser.add_argument(
        "--skip-history-exports",
        action="store_true",
        help="Do not export selected inventors' pre-cutoff history mappings/texts.",
    )
    return parser.parse_args()


def resolve_input(path: str) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate.resolve()
    rooted = (KDD_ROOT / candidate).resolve()
    if rooted.exists():
        return rooted
    raise FileNotFoundError(path)


def resolve_output(path: str) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (KDD_ROOT / candidate).resolve()


def source_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"


def batched(rows: Iterable[tuple], size: int) -> Iterator[list[tuple]]:
    batch: list[tuple] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def open_connection(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-262144")
    return connection


def cache_is_current(
    connection: sqlite3.Connection, patent_path: Path, inventor_path: Path
) -> bool:
    try:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    except sqlite3.OperationalError:
        return False
    expected = {
        "schema_version": SCHEMA_VERSION,
        "complete": "1",
        "patent_source": source_signature(patent_path),
        "inventor_source": source_signature(inventor_path),
    }
    return all(metadata.get(key) == value for key, value in expected.items())


def reset_cache(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        DROP TABLE IF EXISTS metadata;
        DROP TABLE IF EXISTS patents;
        DROP TABLE IF EXISTS inventor_edges;
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE patents (
            patent_id TEXT PRIMARY KEY,
            patent_date TEXT NOT NULL,
            patent_year INTEGER NOT NULL,
            patent_title TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE inventor_edges (
            patent_id TEXT NOT NULL,
            inventor_id TEXT NOT NULL,
            inventor_sequence INTEGER NOT NULL,
            inventor_first TEXT NOT NULL,
            inventor_last TEXT NOT NULL
        );
        """
    )
    connection.commit()


def patent_rows(path: Path) -> Iterator[tuple]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            patent_id = str(row.get("patent_id") or "").strip()
            patent_date = str(row.get("patent_date") or "").strip()
            if (
                not patent_id
                or str(row.get("patent_type") or "").strip().lower() != "utility"
                or str(row.get("withdrawn") or "0").strip() not in {"", "0", "false", "False"}
                or len(patent_date) < 4
                or not patent_date[:4].isdigit()
            ):
                continue
            yield (
                patent_id,
                patent_date,
                int(patent_date[:4]),
                str(row.get("patent_title") or "").strip(),
            )


def inventor_rows(path: Path) -> Iterator[tuple]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            patent_id = str(row.get("patent_id") or "").strip()
            inventor_id = str(row.get("inventor_id") or "").strip()
            if not patent_id or not inventor_id:
                continue
            try:
                sequence = int(row.get("inventor_sequence") or 0)
            except (TypeError, ValueError):
                sequence = 0
            yield (
                patent_id,
                inventor_id,
                sequence,
                str(row.get("raw_inventor_name_first") or "").strip(),
                str(row.get("raw_inventor_name_last") or "").strip(),
            )


def ingest_rows(
    connection: sqlite3.Connection,
    sql: str,
    rows: Iterable[tuple],
    batch_size: int,
    label: str,
) -> int:
    count = 0
    started = time.monotonic()
    for batch in batched(rows, batch_size):
        connection.executemany(sql, batch)
        connection.commit()
        count += len(batch)
        elapsed = max(time.monotonic() - started, 1e-9)
        print(f"cache_{label}={count:,} rate={count / elapsed:,.0f}/s", flush=True)
    return count


def ensure_cache(
    connection: sqlite3.Connection,
    patent_path: Path,
    inventor_path: Path,
    args: argparse.Namespace,
) -> None:
    if cache_is_current(connection, patent_path, inventor_path) and not args.rebuild_cache:
        print("cache_status=reused", flush=True)
        return
    print("cache_status=building", flush=True)
    reset_cache(connection)
    patent_count = ingest_rows(
        connection,
        "INSERT OR REPLACE INTO patents VALUES (?, ?, ?, ?)",
        patent_rows(patent_path),
        args.batch_size,
        "utility_patents",
    )
    edge_count = ingest_rows(
        connection,
        "INSERT INTO inventor_edges VALUES (?, ?, ?, ?, ?)",
        inventor_rows(inventor_path),
        args.batch_size,
        "inventor_edges",
    )
    print("cache_index=patent_id", flush=True)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inventor_edges_patent ON inventor_edges(patent_id)"
    )
    connection.commit()
    print("cache_index=inventor_id", flush=True)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inventor_edges_inventor ON inventor_edges(inventor_id)"
    )
    connection.commit()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "complete": "1",
        "patent_source": source_signature(patent_path),
        "inventor_source": source_signature(inventor_path),
        "utility_patent_count": str(patent_count),
        "raw_inventor_edge_count": str(edge_count),
    }
    connection.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", metadata.items()
    )
    connection.commit()
    print(f"cache_status=complete patents={patent_count:,} edges={edge_count:,}", flush=True)


def load_year_tasks(
    connection: sqlite3.Connection, years: Sequence[int], progress_every: int
) -> dict[int, list[dict]]:
    placeholders = ",".join("?" for _ in years)
    query = f"""
        SELECT p.patent_id, p.patent_date, p.patent_year, p.patent_title,
               e.inventor_id, e.inventor_sequence, e.inventor_first, e.inventor_last
        FROM patents AS p
        JOIN inventor_edges AS e ON e.patent_id = p.patent_id
        WHERE p.patent_year IN ({placeholders})
        ORDER BY p.patent_year, p.patent_id, e.inventor_sequence, e.inventor_id
    """
    tasks_by_year: dict[int, list[dict]] = {year: [] for year in years}
    current_id = ""
    current: dict | None = None
    seen_members: set[str] = set()
    scanned = 0

    def flush() -> None:
        nonlocal current, seen_members
        if current is not None:
            current["team_size"] = len(current["team_members"])
            current["team_size_bucket"] = team_size_bucket(current["team_size"])
            tasks_by_year[current["year"]].append(current)
        current = None
        seen_members = set()

    for row in connection.execute(query, tuple(years)):
        scanned += 1
        if progress_every and scanned % progress_every == 0:
            print(f"task_inventor_edges={scanned:,}", flush=True)
        patent_id, date, year, title, inventor_id, sequence, first, last = row
        if patent_id != current_id:
            flush()
            current_id = patent_id
            current = {
                "patent_id": patent_id,
                "patent_date": date,
                "year": int(year),
                "title": title,
                "team_members": [],
            }
        if inventor_id in seen_members:
            continue
        seen_members.add(inventor_id)
        name = " ".join(part for part in (first, last) if part).strip()
        current["team_members"].append(
            {
                "inventor_id": inventor_id,
                "name": name,
                "sequence": int(sequence),
            }
        )
    flush()
    print(
        "loaded_year_tasks="
        + ",".join(f"{year}:{len(tasks_by_year[year]):,}" for year in years),
        flush=True,
    )
    return tasks_by_year


def history_counts_for_task_inventors(
    connection: sqlite3.Connection,
    tasks_by_year: dict[int, list[dict]],
    train_year: int,
    test_year: int,
) -> dict[str, tuple[int, int]]:
    inventor_ids = sorted(
        {
            member["inventor_id"]
            for tasks in tasks_by_year.values()
            for task in tasks
            for member in task["team_members"]
        }
    )
    connection.execute("DROP TABLE IF EXISTS temp.target_inventors")
    connection.execute(
        "CREATE TEMP TABLE target_inventors(inventor_id TEXT PRIMARY KEY) WITHOUT ROWID"
    )
    connection.executemany(
        "INSERT INTO target_inventors VALUES (?)", ((value,) for value in inventor_ids)
    )
    connection.execute("ANALYZE temp.target_inventors")
    print(f"target_task_inventors={len(inventor_ids):,}", flush=True)
    query = """
        SELECT e.inventor_id,
               COUNT(DISTINCT CASE WHEN p.patent_year < ? THEN p.patent_id END),
               COUNT(DISTINCT CASE WHEN p.patent_year < ? THEN p.patent_id END)
        FROM target_inventors AS t
        JOIN inventor_edges AS e ON e.inventor_id = t.inventor_id
        JOIN patents AS p ON p.patent_id = e.patent_id
        WHERE p.patent_year < ?
        GROUP BY e.inventor_id
    """
    counts = {
        str(inventor_id): (int(pre_train), int(pre_test))
        for inventor_id, pre_train, pre_test in connection.execute(
            query, (train_year, test_year, test_year)
        )
    }
    print(f"inventors_with_history={len(counts):,}", flush=True)
    return counts


def filter_history_qualified_tasks(
    tasks: Sequence[dict],
    history_counts: dict[str, tuple[int, int]],
    count_index: int,
    cutoff_year: int,
    min_team_size: int,
    min_history: int,
) -> list[dict]:
    selected: list[dict] = []
    for task in tasks:
        if task["team_size"] < min_team_size:
            continue
        member_counts = [
            history_counts.get(member["inventor_id"], (0, 0))[count_index]
            for member in task["team_members"]
        ]
        if not member_counts or min(member_counts) < min_history:
            continue
        task["history_cutoff_year"] = cutoff_year
        task["min_inventor_history_patents"] = min(member_counts)
        task["mean_inventor_history_patents"] = sum(member_counts) / len(member_counts)
        selected.append(task)
    return selected


def deterministic_working_pool(rows: Sequence[dict], size: int, seed: int) -> list[dict]:
    if size <= 0 or size >= len(rows):
        return list(rows)
    return stratified_partition(rows, [size], seed)[0]


def history_patent_map(
    connection: sqlite3.Connection,
    working_by_year: dict[int, list[dict]],
    train_year: int,
    test_year: int,
) -> tuple[dict[str, list[tuple[str, int]]], dict[str, int]]:
    needs: dict[str, int] = defaultdict(int)
    for year, tasks in working_by_year.items():
        mask = 1 if year == train_year else 2
        for task in tasks:
            for member in task["team_members"]:
                needs[member["inventor_id"]] |= mask
    connection.execute("DROP TABLE IF EXISTS temp.working_inventors")
    connection.execute(
        "CREATE TEMP TABLE working_inventors(inventor_id TEXT PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID"
    )
    connection.executemany(
        "INSERT INTO working_inventors VALUES (?, ?)", sorted(needs.items())
    )
    connection.execute("ANALYZE temp.working_inventors")
    query = """
        SELECT e.patent_id, e.inventor_id, p.patent_year, w.mask
        FROM working_inventors AS w
        JOIN inventor_edges AS e ON e.inventor_id = w.inventor_id
        JOIN patents AS p ON p.patent_id = e.patent_id
        WHERE p.patent_year < ?
    """
    mapping: dict[str, list[tuple[str, int]]] = defaultdict(list)
    edges = 0
    for patent_id, inventor_id, year, need_mask in connection.execute(query, (test_year,)):
        profile_mask = 0
        if int(year) < train_year and int(need_mask) & 1:
            profile_mask |= 1
        if int(year) < test_year and int(need_mask) & 2:
            profile_mask |= 2
        if profile_mask:
            mapping[str(patent_id)].append((str(inventor_id), profile_mask))
            edges += 1
    print(
        f"working_inventors={len(needs):,} history_patents={len(mapping):,} "
        f"history_edges={edges:,}",
        flush=True,
    )
    return dict(mapping), needs


def scan_cpc(
    cpc_path: Path,
    working_by_year: dict[int, list[dict]],
    history_mapping: dict[str, list[tuple[str, int]]],
    allowed_types: set[str],
    progress_every: int,
) -> tuple[dict[int, dict[str, Counter[str]]], int]:
    task_lookup = {
        task["patent_id"]: task for tasks in working_by_year.values() for task in tasks
    }
    profiles: dict[int, dict[str, Counter[str]]] = {
        1: defaultdict(Counter),
        2: defaultdict(Counter),
    }
    matched_rows = 0
    scanned = 0
    with cpc_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                print(
                    f"cpc_rows={scanned:,} matched_rows={matched_rows:,}", flush=True
                )
            cpc_type = str(row.get("cpc_type") or "").strip().lower()
            if allowed_types and cpc_type not in allowed_types:
                continue
            patent_id = str(row.get("patent_id") or "").strip()
            section = str(row.get("cpc_section") or "").strip()
            group = str(row.get("cpc_group") or "").strip()
            matched = False
            task = task_lookup.get(patent_id)
            if task is not None and group:
                task.setdefault("_cpc_groups", {})[group] = {
                    "section": section,
                    "class": str(row.get("cpc_class") or "").strip(),
                    "subclass": str(row.get("cpc_subclass") or "").strip(),
                    "group": group,
                    "type": cpc_type,
                }
                matched = True
            history_edges = history_mapping.get(patent_id)
            if history_edges and section:
                for inventor_id, mask in history_edges:
                    if mask & 1:
                        profiles[1][inventor_id][section] += 1.0
                    if mask & 2:
                        profiles[2][inventor_id][section] += 1.0
                matched = True
            if matched:
                matched_rows += 1
    print(f"cpc_rows={scanned:,} matched_rows={matched_rows:,}", flush=True)
    return profiles, scanned


def role_filter_tasks(
    tasks: Sequence[dict],
    profiles: dict[str, Counter[str]],
    min_groups: int,
    min_jsd: float,
) -> list[dict]:
    selected: list[dict] = []
    for task in tasks:
        cpc_groups = task.pop("_cpc_groups", {})
        mean_jsd, min_pair_jsd, pair_count = pairwise_jsd_stats(
            (member["inventor_id"] for member in task["team_members"]), profiles
        )
        task["cpc_groups"] = [cpc_groups[key] for key in sorted(cpc_groups)]
        task["direct_cpc_group_count"] = len(cpc_groups)
        task["inventor_jsd_cpc_section_mean"] = mean_jsd
        task["inventor_jsd_cpc_section_min"] = min_pair_jsd
        task["inventor_jsd_pair_count"] = pair_count
        if len(cpc_groups) < min_groups or mean_jsd < min_jsd:
            continue
        selected.append(task)
    return selected


def compact_record(task: dict, split: str) -> dict:
    members = [
        {"inventor_id": row["inventor_id"], "name": row["name"]}
        for row in task["team_members"]
    ]
    inventor_ids = [row["inventor_id"] for row in members]
    inventor_names = [row["name"] for row in members]
    cpc_groups = task["cpc_groups"]
    features = {
        "inventor_count": task["team_size"],
        "inventor_jsd_cpc_section_mean": task["inventor_jsd_cpc_section_mean"],
        "inventor_jsd_cpc_section_min": task["inventor_jsd_cpc_section_min"],
        "inventor_jsd_pair_count": task["inventor_jsd_pair_count"],
        "direct_cpc_group_count": task["direct_cpc_group_count"],
        "min_inventor_history_patents_pre_cutoff": task["min_inventor_history_patents"],
        "mean_inventor_history_patents_pre_cutoff": task["mean_inventor_history_patents"],
        "history_cutoff_year": task["history_cutoff_year"],
        # Compatibility aliases for the current DBLP role-aware scripts.
        "author_count": task["team_size"],
        "author_jsd_l0_mean": task["inventor_jsd_cpc_section_mean"],
        "high_conf_direct_node_count": task["direct_cpc_group_count"],
    }
    return {
        "domain": "uspto",
        "task_type": "utility_patent",
        "patent_id": task["patent_id"],
        "paper_id": task["patent_id"],
        "title": task["title"],
        "abstract": "",
        "patent_date": task["patent_date"],
        "year": task["year"],
        "venue": "",
        "history_cutoff_year": task["history_cutoff_year"],
        "team_size": task["team_size"],
        "team_size_bucket": task["team_size_bucket"],
        "team_members": members,
        "team_inventor_ids": inventor_ids,
        "team_inventor_names": inventor_names,
        "team_author_ids": inventor_ids,
        "team_author_names": inventor_names,
        "cpc_groups": cpc_groups,
        "fos": [{"name": row["group"], "weight": 1.0} for row in cpc_groups],
        "filter_features": features,
        "split": split,
    }


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def write_ids(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["patent_id"])
        writer.writerows((row["patent_id"],) for row in rows)


def write_tasks_tsv(path: Path, rows: Sequence[dict]) -> None:
    fields = [
        "split",
        "patent_id",
        "title",
        "patent_date",
        "year",
        "history_cutoff_year",
        "team_size",
        "team_inventor_ids",
        "team_inventor_names",
        "inventor_jsd_cpc_section_mean",
        "direct_cpc_group_count",
        "min_inventor_history_patents_pre_cutoff",
        "cpc_groups",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            features = row["filter_features"]
            writer.writerow(
                {
                    "split": row["split"],
                    "patent_id": row["patent_id"],
                    "title": row["title"],
                    "patent_date": row["patent_date"],
                    "year": row["year"],
                    "history_cutoff_year": row["history_cutoff_year"],
                    "team_size": row["team_size"],
                    "team_inventor_ids": "|".join(row["team_inventor_ids"]),
                    "team_inventor_names": "|".join(row["team_inventor_names"]),
                    "inventor_jsd_cpc_section_mean": features[
                        "inventor_jsd_cpc_section_mean"
                    ],
                    "direct_cpc_group_count": features["direct_cpc_group_count"],
                    "min_inventor_history_patents_pre_cutoff": features[
                        "min_inventor_history_patents_pre_cutoff"
                    ],
                    "cpc_groups": "|".join(item["group"] for item in row["cpc_groups"]),
                }
            )


def write_summary(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def export_history_collaborations(
    connection: sqlite3.Connection,
    out_dir: Path,
    patent_records: dict[str, dict],
    focal_patents: dict[str, set[str]],
    focal_names: dict[str, str],
) -> dict[str, int]:
    """Export full historical teams and focal-inventor collaboration edges."""

    connection.execute("DROP TABLE IF EXISTS temp.export_history_patents")
    connection.execute(
        "CREATE TEMP TABLE export_history_patents(patent_id TEXT PRIMARY KEY) WITHOUT ROWID"
    )
    connection.executemany(
        "INSERT INTO export_history_patents VALUES (?)",
        ((patent_id,) for patent_id in sorted(patent_records)),
    )
    connection.execute("ANALYZE temp.export_history_patents")
    query = """
        SELECT p.patent_id, p.patent_date, p.patent_year, p.patent_title,
               e.inventor_id, e.inventor_sequence, e.inventor_first, e.inventor_last
        FROM export_history_patents AS h
        JOIN patents AS p ON p.patent_id = h.patent_id
        JOIN inventor_edges AS e ON e.patent_id = h.patent_id
        ORDER BY p.patent_id, e.inventor_sequence, e.inventor_id
    """
    teams_path = out_dir / "history_patent_teams.tsv"
    collaboration_patents_path = out_dir / "inventor_collaboration_patents.tsv"
    team_patent_count = 0
    team_inventor_edges = 0
    collaboration_patent_edges = 0
    collaborative_history_patents: Counter[str] = Counter()
    solo_history_patents: Counter[str] = Counter()
    collaborator_sets: dict[str, set[str]] = defaultdict(set)
    collaboration_stats: dict[tuple[str, str], list[int]] = {}
    collaborator_names: dict[str, str] = {}

    with teams_path.open("w", encoding="utf-8", newline="") as teams_handle, (
        collaboration_patents_path.open("w", encoding="utf-8", newline="")
    ) as collaboration_handle:
        teams_writer = csv.writer(teams_handle, delimiter="\t")
        teams_writer.writerow(
            [
                "patent_id",
                "patent_date",
                "year",
                "title",
                "team_size",
                "team_inventor_ids",
                "team_inventor_names",
            ]
        )
        collaboration_writer = csv.writer(collaboration_handle, delimiter="\t")
        collaboration_writer.writerow(
            [
                "focal_inventor_id",
                "focal_inventor_name",
                "collaborator_id",
                "collaborator_name",
                "patent_id",
                "patent_date",
                "year",
            ]
        )
        current_patent_id = ""
        current_metadata: tuple[str, int, str] = ("", -1, "")
        current_team: list[tuple[str, str]] = []
        seen_team_ids: set[str] = set()

        def flush_team() -> None:
            nonlocal team_patent_count, team_inventor_edges, collaboration_patent_edges
            if not current_patent_id:
                return
            patent_date, year, title = current_metadata
            team_ids = [inventor_id for inventor_id, _name in current_team]
            team_names = [name for _inventor_id, name in current_team]
            teams_writer.writerow(
                [
                    current_patent_id,
                    patent_date,
                    year,
                    title,
                    len(team_ids),
                    "|".join(team_ids),
                    "|".join(team_names),
                ]
            )
            team_patent_count += 1
            team_inventor_edges += len(team_ids)
            focal_ids = focal_patents.get(current_patent_id, set())
            team_name_by_id = dict(current_team)
            for focal_id in focal_ids:
                collaborators = [value for value in team_ids if value != focal_id]
                if not collaborators:
                    solo_history_patents[focal_id] += 1
                    continue
                collaborative_history_patents[focal_id] += 1
                for collaborator_id in collaborators:
                    collaborator_name = team_name_by_id.get(collaborator_id, "")
                    collaborator_names.setdefault(collaborator_id, collaborator_name)
                    collaborator_sets[focal_id].add(collaborator_id)
                    collaboration_writer.writerow(
                        [
                            focal_id,
                            focal_names.get(focal_id, team_name_by_id.get(focal_id, "")),
                            collaborator_id,
                            collaborator_name,
                            current_patent_id,
                            patent_date,
                            year,
                        ]
                    )
                    collaboration_patent_edges += 1
                    key = (focal_id, collaborator_id)
                    if key not in collaboration_stats:
                        collaboration_stats[key] = [1, year, year]
                    else:
                        stats = collaboration_stats[key]
                        stats[0] += 1
                        stats[1] = min(stats[1], year)
                        stats[2] = max(stats[2], year)

        for (
            patent_id,
            patent_date,
            year,
            title,
            inventor_id,
            _sequence,
            first,
            last,
        ) in connection.execute(query):
            patent_id = str(patent_id)
            if patent_id != current_patent_id:
                flush_team()
                current_patent_id = patent_id
                current_metadata = (str(patent_date), int(year), str(title))
                current_team = []
                seen_team_ids = set()
            inventor_id = str(inventor_id)
            if inventor_id in seen_team_ids:
                continue
            seen_team_ids.add(inventor_id)
            name = " ".join(value for value in (str(first), str(last)) if value).strip()
            current_team.append((inventor_id, name))
        flush_team()

    aggregate_path = out_dir / "inventor_collaborations.tsv"
    with aggregate_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "focal_inventor_id",
                "focal_inventor_name",
                "collaborator_id",
                "collaborator_name",
                "shared_patent_count",
                "first_collaboration_year",
                "last_collaboration_year",
            ]
        )
        for (focal_id, collaborator_id), stats in sorted(collaboration_stats.items()):
            writer.writerow(
                [
                    focal_id,
                    focal_names.get(focal_id, ""),
                    collaborator_id,
                    collaborator_names.get(collaborator_id, ""),
                    stats[0],
                    stats[1],
                    stats[2],
                ]
            )

    summary_path = out_dir / "inventor_collaboration_summary.tsv"
    history_counts = Counter(
        focal_id for focal_ids in focal_patents.values() for focal_id in focal_ids
    )
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "focal_inventor_id",
                "focal_inventor_name",
                "history_patent_count",
                "collaborative_history_patent_count",
                "solo_history_patent_count",
                "unique_historical_collaborators",
            ]
        )
        for focal_id in sorted(focal_names):
            writer.writerow(
                [
                    focal_id,
                    focal_names[focal_id],
                    history_counts.get(focal_id, 0),
                    collaborative_history_patents.get(focal_id, 0),
                    solo_history_patents.get(focal_id, 0),
                    len(collaborator_sets.get(focal_id, set())),
                ]
            )

    return {
        "history_patent_teams": team_patent_count,
        "history_team_inventor_edges": team_inventor_edges,
        "focal_collaborator_pairs": len(collaboration_stats),
        "focal_collaboration_patent_edges": collaboration_patent_edges,
        "focal_inventors_with_collaborators": len(collaborator_sets),
        "focal_inventors_without_collaborators": len(focal_names) - len(collaborator_sets),
    }


def export_history(
    connection: sqlite3.Connection,
    out_dir: Path,
    rows: Sequence[dict],
    cutoff_year: int,
) -> dict[str, int]:
    inventor_names: dict[str, str] = {}
    for row in rows:
        for inventor_id, name in zip(row["team_inventor_ids"], row["team_inventor_names"]):
            inventor_names.setdefault(inventor_id, name)
    connection.execute("DROP TABLE IF EXISTS temp.export_inventors")
    connection.execute(
        "CREATE TEMP TABLE export_inventors(inventor_id TEXT PRIMARY KEY) WITHOUT ROWID"
    )
    connection.executemany(
        "INSERT INTO export_inventors VALUES (?)",
        ((inventor_id,) for inventor_id in sorted(inventor_names)),
    )
    connection.execute("ANALYZE temp.export_inventors")
    query = """
        SELECT DISTINCT e.inventor_id, p.patent_id, p.patent_date, p.patent_year, p.patent_title
        FROM export_inventors AS x
        JOIN inventor_edges AS e ON e.inventor_id = x.inventor_id
        JOIN patents AS p ON p.patent_id = e.patent_id
        WHERE p.patent_year < ?
        ORDER BY e.inventor_id, p.patent_year, p.patent_id
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = out_dir / "inventor_history_patents.tsv"
    patent_records: dict[str, dict] = {}
    focal_patents: dict[str, set[str]] = defaultdict(set)
    counts: Counter[str] = Counter()
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["inventor_id", "inventor_name", "patent_id", "patent_date", "year", "title"]
        )
        for inventor_id, patent_id, date, year, title in connection.execute(
            query, (cutoff_year,)
        ):
            writer.writerow(
                [inventor_id, inventor_names.get(inventor_id, ""), patent_id, date, year, title]
            )
            counts[inventor_id] += 1
            focal_patents[str(patent_id)].add(str(inventor_id))
            patent_records.setdefault(
                patent_id,
                {
                    "id": patent_id,
                    "patent_id": patent_id,
                    "title": title,
                    "patent_date": date,
                    "year": int(year),
                    "text": title,
                },
            )
    write_jsonl(
        out_dir / "history_patent_texts.jsonl",
        [patent_records[key] for key in sorted(patent_records)],
    )
    with (out_dir / "inventor_history_counts.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["inventor_id", "inventor_name", "history_patents_pre_cutoff"])
        for inventor_id in sorted(inventor_names):
            writer.writerow(
                [inventor_id, inventor_names[inventor_id], counts.get(inventor_id, 0)]
            )
    collaboration_stats = export_history_collaborations(
        connection, out_dir, patent_records, focal_patents, inventor_names
    )
    export_stats = {
        "inventors": len(inventor_names),
        "history_edges": sum(counts.values()),
        "unique_history_patents": len(patent_records),
        **collaboration_stats,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(export_stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return export_stats


def write_dataset_files(
    out_dir: Path, stem: str, tasks: Sequence[dict], split: str
) -> list[dict]:
    rows = [compact_record(task, split) for task in tasks]
    write_jsonl(out_dir / f"{stem}.jsonl", rows)
    write_tasks_tsv(out_dir / f"{stem}.tsv", rows)
    write_ids(out_dir / f"{stem}_ids.tsv", rows)
    return rows


def main() -> None:
    args = parse_args()
    patent_path = resolve_input(args.patent_tsv)
    inventor_path = resolve_input(args.inventor_tsv)
    cpc_path = resolve_input(args.cpc_tsv)
    cache_path = resolve_output(args.cache_db)
    out_dir = resolve_output(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.test_year <= args.train_year:
        raise ValueError("test year must be after train year")
    allowed_types = {
        value.strip().lower() for value in args.cpc_types.split(",") if value.strip()
    }

    connection = open_connection(cache_path)
    try:
        ensure_cache(connection, patent_path, inventor_path, args)
        tasks_by_year = load_year_tasks(
            connection, [args.train_year, args.test_year], args.progress_every
        )
        history_counts = history_counts_for_task_inventors(
            connection, tasks_by_year, args.train_year, args.test_year
        )
        history_qualified = {
            args.train_year: filter_history_qualified_tasks(
                tasks_by_year[args.train_year],
                history_counts,
                0,
                args.train_year,
                args.min_team_size,
                args.min_history_patents,
            ),
            args.test_year: filter_history_qualified_tasks(
                tasks_by_year[args.test_year],
                history_counts,
                1,
                args.test_year,
                args.min_team_size,
                args.min_history_patents,
            ),
        }
        print(
            "history_qualified="
            + ",".join(
                f"{year}:{len(rows):,}" for year, rows in history_qualified.items()
            ),
            flush=True,
        )
        working_by_year = {
            args.train_year: deterministic_working_pool(
                history_qualified[args.train_year], args.working_pool_2018, args.seed
            ),
            args.test_year: deterministic_working_pool(
                history_qualified[args.test_year], args.working_pool_2019, args.seed + 1
            ),
        }
        print(
            "working_pool="
            + ",".join(
                f"{year}:{len(rows):,}" for year, rows in working_by_year.items()
            ),
            flush=True,
        )
        history_mapping, _needs = history_patent_map(
            connection, working_by_year, args.train_year, args.test_year
        )
        profiles, cpc_rows_scanned = scan_cpc(
            cpc_path,
            working_by_year,
            history_mapping,
            allowed_types,
            args.progress_every,
        )
        del history_mapping
        role_pool = {
            args.train_year: role_filter_tasks(
                working_by_year[args.train_year],
                profiles[1],
                args.min_direct_cpc_groups,
                args.min_history_section_jsd,
            ),
            args.test_year: role_filter_tasks(
                working_by_year[args.test_year],
                profiles[2],
                args.min_direct_cpc_groups,
                args.min_history_section_jsd,
            ),
        }
        print(
            "role_pool="
            + ",".join(f"{year}:{len(rows):,}" for year, rows in role_pool.items()),
            flush=True,
        )
        required_2018 = args.train_size + args.dev_size
        if len(role_pool[args.train_year]) < required_2018:
            raise RuntimeError(
                f"only {len(role_pool[args.train_year])} qualifying {args.train_year} tasks; "
                f"need {required_2018}. Increase --working-pool-2018."
            )
        if len(role_pool[args.test_year]) < args.test_size:
            raise RuntimeError(
                f"only {len(role_pool[args.test_year])} qualifying {args.test_year} tasks; "
                f"need {args.test_size}. Increase --working-pool-2019."
            )
        train_tasks, dev_tasks = stratified_partition(
            role_pool[args.train_year], [args.train_size, args.dev_size], args.seed
        )
        (test_tasks,) = stratified_partition(
            role_pool[args.test_year], [args.test_size], args.seed
        )
        train_rows = write_dataset_files(out_dir, "train_5000", train_tasks, "train")
        dev_rows = write_dataset_files(
            out_dir, "test_2018_500", dev_tasks, "development"
        )
        test_rows = write_dataset_files(
            out_dir, "test_2019_500_hist_ge5", test_tasks, "test"
        )
        selected_ids = [
            {row["patent_id"] for row in train_rows},
            {row["patent_id"] for row in dev_rows},
            {row["patent_id"] for row in test_rows},
        ]
        if selected_ids[0] & selected_ids[1]:
            raise AssertionError("2018 train/development patent overlap")
        if (selected_ids[0] | selected_ids[1]) & selected_ids[2]:
            raise AssertionError("2018/2019 patent overlap")
        summary_rows = [
            summary_row("train_5000", train_rows),
            summary_row("test_2018_500", dev_rows),
            summary_row("test_2019_500_hist_ge5", test_rows),
        ]
        write_summary(out_dir / "summary.tsv", summary_rows)

        history_exports: dict[str, dict[str, int]] = {}
        if not args.skip_history_exports:
            history_exports["pre_2018"] = export_history(
                connection,
                out_dir / "history_pre_2018",
                train_rows + dev_rows,
                args.train_year,
            )
            history_exports["pre_2019"] = export_history(
                connection,
                out_dir / "history_pre_2019",
                test_rows,
                args.test_year,
            )
        manifest = {
            "domain": "USPTO / PatentsView",
            "schema_version": 1,
            "seed": args.seed,
            "raw_inputs": {
                "patent_tsv": str(patent_path),
                "inventor_tsv": str(inventor_path),
                "cpc_current_tsv": str(cpc_path),
            },
            "cache_db": str(cache_path),
            "task_mapping": {
                "task": "utility patent with withdrawn=0",
                "expert": "inventor_id",
                "task_node": "CPC group",
                "history": "earlier non-withdrawn utility patents",
                "history_specialty_profile": "CPC section occurrence counts",
            },
            "filter": {
                "min_team_size": args.min_team_size,
                "min_history_patents_per_inventor": args.min_history_patents,
                "min_direct_cpc_groups": args.min_direct_cpc_groups,
                "min_pairwise_mean_history_cpc_section_jsd": args.min_history_section_jsd,
                "jsd_log_base": "natural",
                "cpc_types": sorted(allowed_types),
            },
            "working_pool": {
                "method": "seeded team-size-stratified sample after team/history filtering and before CPC/JSD filtering",
                str(args.train_year): len(working_by_year[args.train_year]),
                str(args.test_year): len(working_by_year[args.test_year]),
            },
            "pool_counts": {
                "all_year_tasks": {
                    str(year): len(rows) for year, rows in tasks_by_year.items()
                },
                "history_qualified": {
                    str(year): len(rows) for year, rows in history_qualified.items()
                },
                "role_qualified_working_pool": {
                    str(year): len(rows) for year, rows in role_pool.items()
                },
            },
            "cpc_rows_scanned": cpc_rows_scanned,
            "splits": {
                "train_5000": {
                    "year": args.train_year,
                    "history": f"patent_year < {args.train_year}",
                    "size": len(train_rows),
                },
                "test_2018_500": {
                    "year": args.train_year,
                    "history": f"patent_year < {args.train_year}",
                    "size": len(dev_rows),
                    "purpose": "internal development/tuning",
                },
                "test_2019_500_hist_ge5": {
                    "year": args.test_year,
                    "history": f"patent_year < {args.test_year}",
                    "size": len(test_rows),
                    "purpose": "formal temporal test",
                },
            },
            "paper_disjoint": True,
            "expert_disjoint": False,
            "compatibility_aliases": {
                "paper_id": "patent_id",
                "team_author_ids": "team_inventor_ids",
                "author_jsd_l0_mean": "inventor_jsd_cpc_section_mean",
                "high_conf_direct_node_count": "direct_cpc_group_count",
                "fos": "CPC groups with unit weights",
            },
            "history_exports": history_exports,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary_rows, ensure_ascii=False, indent=2), flush=True)
        print(f"out_dir={out_dir}", flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
