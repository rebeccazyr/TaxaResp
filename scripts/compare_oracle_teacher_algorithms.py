#!/usr/bin/env python3
"""Compare exhaustive-enumeration and exact-DP Oracle teacher outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive-dir", required=True)
    parser.add_argument("--dp-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--j-abs-tol", type=float, default=1e-7)
    parser.add_argument("--j-rel-tol", type=float, default=1e-7)
    return parser.parse_args()


def read_jsonl(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            paper_id = str(row["paper_id"])
            if paper_id in rows:
                raise ValueError(f"duplicate paper_id in {path}: {paper_id}")
            rows[paper_id] = row
    return rows


def cut_set(row: dict) -> frozenset[tuple[str, str]]:
    return frozenset(
        (str(edge["parent_node_id"]), str(edge["child_node_id"]))
        for edge in row.get("cut_edges") or []
    )


def format_cuts(cuts: frozenset[tuple[str, str]]) -> str:
    return " ; ".join(f"{parent}->{child}" for parent, child in sorted(cuts))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    exhaustive_dir = Path(args.exhaustive_dir)
    dp_dir = Path(args.dp_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exhaustive = read_jsonl(exhaustive_dir / "per_paper.jsonl")
    dp = read_jsonl(dp_dir / "per_paper.jsonl")
    if set(exhaustive) != set(dp):
        missing_exhaustive = sorted(set(dp) - set(exhaustive))
        missing_dp = sorted(set(exhaustive) - set(dp))
        raise ValueError(
            f"paper sets differ: missing_exhaustive={missing_exhaustive[:5]} "
            f"missing_dp={missing_dp[:5]}"
        )

    rows: list[dict[str, object]] = []
    for paper_id in exhaustive:
        exhaustive_row = exhaustive[paper_id]
        dp_row = dp[paper_id]
        exhaustive_skip = str(exhaustive_row.get("skip_reason") or "")
        dp_skip = str(dp_row.get("skip_reason") or "")
        skip_equal = exhaustive_skip == dp_skip
        exhaustive_j = exhaustive_row.get("best_j")
        dp_j = dp_row.get("best_j")
        if exhaustive_j is None or dp_j is None:
            j_equal = exhaustive_j is None and dp_j is None and skip_equal
            j_delta: float | str = ""
        else:
            exhaustive_j = float(exhaustive_j)
            dp_j = float(dp_j)
            j_equal = math.isclose(
                exhaustive_j,
                dp_j,
                abs_tol=args.j_abs_tol,
                rel_tol=args.j_rel_tol,
            )
            j_delta = dp_j - exhaustive_j

        exhaustive_cuts = cut_set(exhaustive_row)
        dp_cuts = cut_set(dp_row)
        cut_equal = exhaustive_cuts == dp_cuts
        if exhaustive_skip or dp_skip:
            status = "skip_match" if skip_equal and j_equal else "skip_mismatch"
        elif j_equal and cut_equal:
            status = "exact_match"
        elif j_equal:
            status = "equal_objective_alternative_cut"
        else:
            status = "objective_mismatch"

        rows.append(
            {
                "paper_id": paper_id,
                "team_size": int(exhaustive_row["team_size"]),
                "node_count": int(exhaustive_row["node_count"]),
                "exhaustive_skip_reason": exhaustive_skip,
                "dp_skip_reason": dp_skip,
                "exhaustive_best_j": "" if exhaustive_j is None else exhaustive_j,
                "dp_best_j": "" if dp_j is None else dp_j,
                "j_delta": j_delta,
                "j_equal": int(j_equal),
                "cut_equal": int(cut_equal),
                "exhaustive_cuts": format_cuts(exhaustive_cuts),
                "dp_cuts": format_cuts(dp_cuts),
                "status": status,
            }
        )

    status_counts = {
        status: sum(1 for row in rows if row["status"] == status)
        for status in sorted({str(row["status"]) for row in rows})
    }
    summary = {
        "exhaustive_dir": str(exhaustive_dir),
        "dp_dir": str(dp_dir),
        "papers": len(rows),
        "j_abs_tol": args.j_abs_tol,
        "j_rel_tol": args.j_rel_tol,
        "j_equal_count": sum(int(row["j_equal"]) for row in rows),
        "cut_equal_count": sum(int(row["cut_equal"]) for row in rows),
        "status_counts": status_counts,
        "passed": not any(
            status in status_counts
            for status in ("objective_mismatch", "skip_mismatch")
        ),
    }
    write_tsv(out_dir / "per_paper_algorithm_comparison.tsv", rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
