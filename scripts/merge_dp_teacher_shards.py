#!/usr/bin/env python3
"""Merge non-overlapping exact-DP teacher shards into one canonical output."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


TSV_FILES = (
    "summary.tsv",
    "edge_labels.tsv",
    "region_assignments.tsv",
    "cut_summary.tsv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    args = parse_args()
    shard_dirs = [Path(value) for value in args.shard_dirs]
    configs = [json.loads((path / "run_config.json").read_text(encoding="utf-8")) for path in shard_dirs]
    ordered = sorted(zip(shard_dirs, configs), key=lambda item: int(item[1].get("start_paper", 1)))

    expected_start = 1
    for shard_dir, config in ordered:
        start = int(config.get("start_paper", 1))
        count = int(config["papers_requested"])
        if start != expected_start:
            raise ValueError(
                f"non-contiguous shard range at {shard_dir}: start={start}, expected={expected_start}"
            )
        expected_start += count

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename in TSV_FILES:
        rows: list[dict[str, object]] = []
        for shard_dir, _ in ordered:
            rows.extend(read_tsv(shard_dir / filename))
        write_tsv(out_dir / filename, rows)

    paper_rows: list[dict] = []
    for shard_dir, _ in ordered:
        paper_rows.extend(iter_jsonl(shard_dir / "per_paper.jsonl"))
    paper_rows.sort(key=lambda row: int(row["paper_index"]))
    paper_indices = [int(row["paper_index"]) for row in paper_rows]
    expected_indices = list(range(1, expected_start))
    if paper_indices != expected_indices:
        raise ValueError(
            "paper indices across DP shards are not exactly contiguous "
            f"1..{expected_start - 1}"
        )
    paper_ids = [str(row["paper_id"]) for row in paper_rows]
    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("duplicate paper ids across DP shards")
    with (out_dir / "per_paper.jsonl").open("w", encoding="utf-8") as f:
        for row in paper_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    base = dict(ordered[0][1])
    ignored = {
        "start_paper",
        "max_papers",
        "papers_requested",
        "papers_completed",
        "papers_skipped",
        "skip_reasons",
        "total_combinations_equivalent",
    }
    for _, config in ordered[1:]:
        for key, value in base.items():
            if key not in ignored and config.get(key) != value:
                raise ValueError(f"shard config mismatch for {key}: {value!r} != {config.get(key)!r}")

    skip_reasons: Counter[str] = Counter()
    for _, config in ordered:
        skip_reasons.update({str(key): int(value) for key, value in config["skip_reasons"].items()})
    base.update(
        {
            "start_paper": 1,
            "max_papers": len(paper_rows),
            "papers_requested": len(paper_rows),
            "papers_completed": sum(int(config["papers_completed"]) for _, config in ordered),
            "papers_skipped": sum(int(config["papers_skipped"]) for _, config in ordered),
            "skip_reasons": dict(sorted(skip_reasons.items())),
            "total_combinations_equivalent": sum(
                int(config["total_combinations_equivalent"]) for _, config in ordered
            ),
            "merged_from_shards": [str(path) for path, _ in ordered],
        }
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(base, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(base, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
