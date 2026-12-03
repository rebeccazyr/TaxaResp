#!/usr/bin/env python3
"""Export the 30/50/70 coverage pools in the portable P-folder layout."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Iterator, TextIO


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = REPO_ROOT / "outputs/candidate_pool_experiment"
P_HISTORY = (
    EXPERIMENT_ROOT
    / "pre2019_sampled_10k/pre19_expert_history_inputs"
)
G_HISTORY = (
    EXPERIMENT_ROOT
    / "gt_covered_matched_10k/gt_cover_expert_history_inputs"
)
TEST_JSONL = REPO_ROOT / "data/dblp/test_2019_500.jsonl"
DBLP_JSON = Path(
    os.environ.get("DBLP_V12_JSON", REPO_ROOT / "data/raw/dblp.v12.json")
)
POOL_LABELS = {
    "gt_coverage_30_10k": "GT Coverage 30% Pool (10K)",
    "gt_coverage_50_10k": "GT Coverage 50% Pool (10K)",
    "gt_coverage_70_10k": "GT Coverage 70% Pool (10K)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=EXPERIMENT_ROOT / "portable_coverage_pools",
    )
    return parser.parse_args()


def author_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def load_candidate_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        author_id = str(row.get("author_id") or "").strip()
        if not author_id or author_id in result:
            raise ValueError(f"empty or duplicate author ID in {path}")
        result[author_id] = row
    if len(result) != 10_000:
        raise ValueError(f"expected 10,000 authors in {path}, found {len(result)}")
    return result


def load_test_teams(path: Path) -> list[tuple[str, list[str]]]:
    result: list[tuple[str, list[str]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or row.get("id") or "").strip()
            authors = list(dict.fromkeys(str(value) for value in row["team_author_ids"]))
            if not paper_id or not authors:
                raise ValueError(f"invalid test row in {path}")
            result.append((paper_id, authors))
    return result


def iter_history_rows(path: Path) -> Iterator[tuple[str, str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"author_id", "author_name", "history_paper_id"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path} missing columns {sorted(required)}")
        for row in reader:
            author_id = str(row.get("author_id") or "").strip()
            author_name = str(row.get("author_name") or "")
            paper_id = str(row.get("history_paper_id") or "").strip()
            if not author_id or not paper_id:
                raise ValueError(f"invalid author-history row in {path}")
            yield author_id, author_name, paper_id


def paper_id_from_json(row: dict[str, object]) -> str:
    return str(row.get("id") or row.get("paper_id") or "").strip()


def open_tsv_writer(
    stack: ExitStack,
    path: Path,
    fields: list[str],
) -> csv.DictWriter:
    handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    return writer


def write_summary(
    path: Path,
    label: str,
    pool: set[str],
    teams: list[tuple[str, list[str]]],
    history_counts: Counter[str],
    text_papers: set[str],
    fos_rows: int,
) -> None:
    gt_authors = {author_id for _, team in teams for author_id in team}
    fully_covered = sum(1 for _, team in teams if set(team) <= pool)
    missing = pool - set(history_counts)
    below_minimum = {
        author_id for author_id, count in history_counts.items() if count < 5
    }
    rows = [
        ("pool_label", POOL_LABELS[label]),
        ("dblp_json", DBLP_JSON),
        ("test_jsonl", TEST_JSONL),
        ("cutoff_year", 2019),
        ("minimum_history", 5),
        ("sampling_seed", 13),
        ("scanned_records", 4_894_081),
        ("candidate_authors", len(pool)),
        ("authors_with_text_history", len(history_counts)),
        ("authors_missing_text_history", len(missing)),
        ("authors_below_minimum_text_history", len(below_minimum)),
        ("unique_history_papers_with_text", len(text_papers)),
        ("author_history_edges", sum(history_counts.values())),
        ("min_history_per_author", min(history_counts.values())),
        ("max_history_per_author", max(history_counts.values())),
        ("mean_history_per_author", sum(history_counts.values()) / len(history_counts)),
        ("skipped_history_papers_no_text", 0),
        ("fos_weight_rows", fos_rows),
        ("test_gt_authors", len(gt_authors)),
        ("test_gt_authors_in_pool", len(gt_authors & pool)),
        ("test_gt_author_coverage", len(gt_authors & pool) / len(gt_authors)),
        ("test_tasks", len(teams)),
        ("fully_gt_covered_test_tasks", fully_covered),
        ("fully_gt_covered_test_task_rate", fully_covered / len(teams)),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t").writerows([["metric", "value"], *rows])
    if missing or below_minimum:
        raise RuntimeError(
            f"{label}: missing histories={len(missing)}, below minimum={len(below_minimum)}"
        )


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    labels = list(POOL_LABELS)
    pools = {
        label: set(
            load_candidate_rows(EXPERIMENT_ROOT / label / "candidate_pool.tsv")
        )
        for label in labels
    }
    candidate_rows = {
        label: load_candidate_rows(EXPERIMENT_ROOT / label / "candidate_pool.tsv")
        for label in labels
    }
    teams = load_test_teams(TEST_JSONL)
    gt_authors = {author_id for _, team in teams for author_id in team}

    building_dirs: dict[str, Path] = {}
    final_dirs: dict[str, Path] = {}
    for label in labels:
        final_dir = output_root / label
        building_dir = output_root / f".{label}.building"
        if final_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing folder: {final_dir}")
        if building_dir.exists():
            raise FileExistsError(
                f"incomplete build folder exists; inspect or remove it: {building_dir}"
            )
        (building_dir / "expert_history_inputs").mkdir(parents=True)
        building_dirs[label] = building_dir
        final_dirs[label] = final_dir

    # Top-level membership files use exactly the same schemas as the supplied P folder.
    for label in labels:
        with (building_dirs[label] / "candidate_pool.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            fields = ["author_id", "pre2019_history_count", "history_stratum", "source"]
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for author_id in sorted(pools[label], key=author_sort_key):
                source = candidate_rows[label][author_id]
                writer.writerow({field: source.get(field, "") for field in fields})
        with (building_dirs[label] / "test_gt_coverage.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["author_id", "in_candidate_pool"])
            for author_id in sorted(gt_authors, key=author_sort_key):
                writer.writerow([author_id, int(author_id in pools[label])])

    author_memberships: dict[str, list[str]] = defaultdict(list)
    for label, pool in pools.items():
        for author_id in pool:
            author_memberships[author_id].append(label)

    history_counts = {label: Counter() for label in labels}
    paper_authors: dict[str, dict[str, list[str]]] = {
        label: defaultdict(list) for label in labels
    }
    p_papers: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    with ExitStack() as stack:
        history_writers = {
            label: open_tsv_writer(
                stack,
                building_dirs[label]
                / "expert_history_inputs/author_history_papers.tsv",
                ["author_id", "author_name", "history_paper_id"],
            )
            for label in labels
        }
        for source_index, path in enumerate(
            (
                P_HISTORY / "author_history_papers.tsv",
                G_HISTORY / "author_history_papers.tsv",
            )
        ):
            for author_id, author_name, paper_id in iter_history_rows(path):
                if source_index == 0:
                    p_papers.add(paper_id)
                pair = (author_id, paper_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                for label in author_memberships.get(author_id, []):
                    history_writers[label].writerow(
                        {
                            "author_id": author_id,
                            "author_name": author_name,
                            "history_paper_id": paper_id,
                        }
                    )
                    history_counts[label][author_id] += 1
                    paper_authors[label][paper_id].append(author_id)

    # Rebuild pool-specific JSONL rows so matched_smoke_author_ids reflects the
    # intermediate pool rather than whichever source pool supplied the text.
    seen_text_ids: set[str] = set()
    text_papers = {label: set() for label in labels}
    with ExitStack() as stack:
        text_handles: dict[str, TextIO] = {
            label: stack.enter_context(
                (
                    building_dirs[label]
                    / "expert_history_inputs/history_paper_texts.jsonl"
                ).open("w", encoding="utf-8")
            )
            for label in labels
        }
        for path in (
            P_HISTORY / "history_paper_texts.jsonl",
            G_HISTORY / "history_paper_texts.jsonl",
        ):
            with path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    paper_id = paper_id_from_json(row)
                    if not paper_id:
                        raise ValueError(f"missing paper ID at {path}:{line_number}")
                    if paper_id in seen_text_ids:
                        continue
                    seen_text_ids.add(paper_id)
                    for label in labels:
                        matched = paper_authors[label].get(paper_id)
                        if not matched:
                            continue
                        output_row = dict(row)
                        output_row["matched_smoke_author_ids"] = sorted(
                            set(matched), key=author_sort_key
                        )
                        text_handles[label].write(
                            json.dumps(
                                output_row,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        text_papers[label].add(paper_id)

    for label in labels:
        expected = set(paper_authors[label])
        if text_papers[label] != expected:
            raise RuntimeError(
                f"{label}: missing text for {len(expected - text_papers[label])} papers; "
                f"unexpected text for {len(text_papers[label] - expected)} papers"
            )

    fos_counts = Counter()
    with ExitStack() as stack:
        fos_writers: dict[str, csv.DictWriter] = {}
        fields: list[str] | None = None
        for source_index, path in enumerate(
            (
                P_HISTORY / "history_paper_fos_weights.tsv",
                G_HISTORY / "history_paper_fos_weights.tsv",
            )
        ):
            with path.open("r", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source, delimiter="\t")
                if not reader.fieldnames or "paper_id" not in reader.fieldnames:
                    raise ValueError(f"invalid FoS table: {path}")
                if fields is None:
                    fields = list(reader.fieldnames)
                    fos_writers = {
                        label: open_tsv_writer(
                            stack,
                            building_dirs[label]
                            / "expert_history_inputs/history_paper_fos_weights.tsv",
                            fields,
                        )
                        for label in labels
                    }
                elif list(reader.fieldnames) != fields:
                    raise ValueError("P and G FoS schemas differ")
                for row in reader:
                    paper_id = str(row.get("paper_id") or "").strip()
                    if source_index == 1 and paper_id in p_papers:
                        continue
                    for label in labels:
                        if paper_id in paper_authors[label]:
                            fos_writers[label].writerow(row)
                            fos_counts[label] += 1

    for label in labels:
        write_summary(
            building_dirs[label] / "expert_history_inputs/summary.tsv",
            label,
            pools[label],
            teams,
            history_counts[label],
            text_papers[label],
            fos_counts[label],
        )
        expected_files = {
            "candidate_pool.tsv",
            "test_gt_coverage.tsv",
            "expert_history_inputs/author_history_papers.tsv",
            "expert_history_inputs/history_paper_fos_weights.tsv",
            "expert_history_inputs/history_paper_texts.jsonl",
            "expert_history_inputs/summary.tsv",
        }
        actual_files = {
            str(path.relative_to(building_dirs[label]))
            for path in building_dirs[label].rglob("*")
            if path.is_file()
        }
        if actual_files != expected_files:
            raise RuntimeError(
                f"{label}: portable folder schema mismatch: {sorted(actual_files)}"
            )

    for label in labels:
        os.rename(building_dirs[label], final_dirs[label])
        print(final_dirs[label])


if __name__ == "__main__":
    main()
