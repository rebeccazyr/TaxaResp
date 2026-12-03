#!/usr/bin/env python3
"""Decode OpenTF Seq2seq output and preserve its generated team size."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

MEMBER_TOKEN = re.compile(r"^m(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexes-pkl", required=True)
    parser.add_argument("--splits-json", required=True)
    parser.add_argument("--pred-csv", required=True)
    parser.add_argument("--target-txt", required=True)
    parser.add_argument("--candidate-member-indices", required=True)
    parser.add_argument("--candidate-authors-tsv", required=True)
    parser.add_argument("--canonical-tasks-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    return parser.parse_args()


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def member_tokens(line: str) -> list[str]:
    return dedupe(
        [token for token in line.strip().split() if MEMBER_TOKEN.fullmatch(token)]
    )


def decode_tokens(tokens: list[str], index_to_author: dict[int, Any]) -> list[str]:
    decoded = []
    for token in tokens:
        match = MEMBER_TOKEN.fullmatch(token)
        if match is None:
            continue
        member_index = int(match.group(1))
        if member_index not in index_to_author:
            raise ValueError(f"Unknown member index in prediction: {token}")
        decoded.append(str(index_to_author[member_index]))
    return dedupe(decoded)


def load_canonical_teams(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    order = []
    teams = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row["paper_id"])
            team = dedupe([str(value) for value in row.get("team_author_ids") or []])
            order.append(paper_id)
            teams[paper_id] = team
    return order, teams


def main() -> None:
    args = parse_args()
    indexes_path = Path(args.indexes_pkl)
    splits_path = Path(args.splits_json)
    prediction_path = Path(args.pred_csv)
    target_path = Path(args.target_txt)
    candidate_path = Path(args.candidate_member_indices)
    candidate_authors_path = Path(args.candidate_authors_tsv)
    canonical_path = Path(args.canonical_tasks_jsonl)
    output_path = Path(args.out_jsonl)

    with indexes_path.open("rb") as file:
        indexes = pickle.load(file)
    with splits_path.open("r", encoding="utf-8") as file:
        splits = json.load(file)

    index_to_task = {int(key): value for key, value in indexes["i2t"].items()}
    paper_order = [str(index_to_task[int(index)]) for index in splits["test"]]
    canonical_order, canonical_teams = load_canonical_teams(canonical_path)
    if paper_order != canonical_order:
        raise ValueError("Seq2seq test order does not match the canonical task order")

    prediction_lines = prediction_path.read_text(encoding="utf-8").splitlines()
    target_lines = target_path.read_text(encoding="utf-8").splitlines()
    if len(prediction_lines) != len(paper_order) or len(target_lines) != len(paper_order):
        raise ValueError(
            "Seq2seq row mismatch: "
            f"predictions={len(prediction_lines)}, targets={len(target_lines)}, "
            f"tasks={len(paper_order)}"
        )

    candidate_tokens = {
        line.strip()
        for line in candidate_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    candidate_index_to_author = {}
    with candidate_authors_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            candidate_index_to_author[int(row["member_index"])] = str(row["author_id"])
    if candidate_tokens != {
        f"m{member_index}" for member_index in candidate_index_to_author
    }:
        raise ValueError(
            "candidate_member_indices.txt and candidate_authors.tsv disagree"
        )
    output_rows = []
    raw_counts = []
    filtered_counts = []
    target_mismatches = 0
    for paper_id, prediction_line, target_line in zip(
        paper_order, prediction_lines, target_lines
    ):
        raw_tokens = member_tokens(prediction_line)
        filtered_tokens = [token for token in raw_tokens if token in candidate_tokens]
        predictions = decode_tokens(filtered_tokens, candidate_index_to_author)
        decoded_target = decode_tokens(
            member_tokens(target_line), candidate_index_to_author
        )
        canonical_gold = canonical_teams[paper_id]
        if set(decoded_target) != set(canonical_gold):
            target_mismatches += 1
        raw_counts.append(len(raw_tokens))
        filtered_counts.append(len(predictions))
        output_rows.append(
            {
                "paper_id": paper_id,
                "ground_truth_author_ids": canonical_gold,
                "predicted_author_ids": predictions,
                "raw_generated_team_size": len(raw_tokens),
                "generated_team_size": len(predictions),
                "candidate_filter_removed": len(raw_tokens) - len(predictions),
            }
        )

    if target_mismatches:
        raise ValueError(
            f"Decoded Seq2seq targets disagree with canonical gold for "
            f"{target_mismatches} tasks"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in output_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = {
        "inputs": {
            "indexes_pkl": str(indexes_path),
            "splits_json": str(splits_path),
            "pred_csv": str(prediction_path),
            "target_txt": str(target_path),
            "candidate_member_indices": str(candidate_path),
            "candidate_authors_tsv": str(candidate_authors_path),
            "canonical_tasks_jsonl": str(canonical_path),
        },
        "prediction_policy": (
            "Decode the complete generated sequence through EOS, deduplicate it, "
            "then retain candidate-pool members without top-k truncation."
        ),
        "tasks": len(output_rows),
        "target_mismatches": target_mismatches,
        "raw_prediction_count": sum(raw_counts),
        "candidate_filtered_prediction_count": sum(filtered_counts),
        "candidate_filter_removed": sum(raw_counts) - sum(filtered_counts),
        "mean_raw_generated_team_size": sum(raw_counts) / len(raw_counts),
        "mean_generated_team_size": sum(filtered_counts) / len(filtered_counts),
        "empty_generated_teams": sum(count == 0 for count in filtered_counts),
        "raw_team_size_histogram": dict(sorted(Counter(raw_counts).items())),
        "generated_team_size_histogram": dict(
            sorted(Counter(filtered_counts).items())
        ),
    }
    audit_path = output_path.with_suffix(".audit.json")
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"predictions={output_path}")
    print(f"audit={audit_path}")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
