#!/usr/bin/env python3
"""Estimate the Stage-1 citation scale from training task/candidate pairs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from array import array
from pathlib import Path
from typing import Iterable, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.citation_proximity import (
    load_undirected_adjacency,
    positive_log_degree_proximities,
    weighted_degrees,
)
from src.stage1_smoke_training import extract_author_ids


DEFAULT_TRAIN_JSONL = Path(
    "outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/"
    "train_5000.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN_JSONL))
    parser.add_argument("--quantile", type=float, default=0.75)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--w-near", type=float, default=0.1)
    parser.add_argument("--w-far", type=float, default=1.0)
    parser.add_argument("--prox-beta", type=float, default=5.0)
    parser.add_argument("--prox-bias", type=float, default=1.0)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_graph_author_ids(graph_dir: Path) -> List[str]:
    nodes_path = graph_dir / "nodes.tsv"
    with nodes_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return [str(row["author_id"]) for row in reader]


def reliability_weight(
    proximity: np.ndarray,
    delta: float,
    w_near: float,
    w_far: float,
    beta: float,
    bias: float,
) -> np.ndarray:
    normalized = proximity / max(float(delta), 1e-12)
    logistic = 1.0 / (1.0 + np.exp(np.clip(beta * (normalized - bias), -80.0, 80.0)))
    return w_near + (w_far - w_near) * logistic


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.quantile <= 1.0:
        raise SystemExit("--quantile must be in [0, 1]")

    graph_dir = Path(args.graph_dir)
    train_path = Path(args.train_jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading_graph=1", flush=True)
    adjacency = load_undirected_adjacency(graph_dir / "edges_undirected.tsv")
    degrees = weighted_degrees(adjacency)
    graph_author_ids = load_graph_author_ids(graph_dir)
    graph_author_set = set(graph_author_ids)

    positive_values = array("d")
    task_count = 0
    eligible_pair_count = 0
    missing_gold_authors: set[str] = set()
    task_rows: List[dict] = []
    for row in iter_jsonl(train_path):
        team = list(dict.fromkeys(extract_author_ids(row)))
        if not team:
            continue
        paper_id = str(row.get("paper_id") or row.get("id") or "")
        missing_gold_authors.update(author_id for author_id in team if author_id not in graph_author_set)
        eligible_pair_count += len(graph_author_ids) - sum(
            author_id in graph_author_set for author_id in team
        )
        proximities = positive_log_degree_proximities(
            team,
            adjacency,
            degrees,
            graph_author_set,
        )
        positive_values.extend(proximities.values())
        task_rows.append(
            {
                "paper_id": paper_id,
                "team_size": len(team),
                "eligible_candidates": len(graph_author_ids)
                - sum(author_id in graph_author_set for author_id in team),
                "positive_proximity_candidates": len(proximities),
            }
        )
        task_count += 1
        if args.progress_every > 0 and task_count % args.progress_every == 0:
            print(
                f"tasks={task_count} positive_pairs={len(positive_values)}",
                flush=True,
            )
        if args.max_tasks > 0 and task_count >= args.max_tasks:
            break

    if missing_gold_authors:
        raise ValueError(
            f"{len(missing_gold_authors)} gold authors are absent from graph nodes"
        )
    if not positive_values:
        raise ValueError("no positive citation proximity values were found")

    values = np.frombuffer(positive_values, dtype=np.float64)
    delta = float(np.quantile(values, args.quantile))
    requested_quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    quantile_values = np.quantile(values, requested_quantiles)
    weights = reliability_weight(
        values,
        delta,
        args.w_near,
        args.w_far,
        args.prox_beta,
        args.prox_bias,
    )

    task_stats_path = out_dir / "task_positive_pair_counts.tsv"
    with task_stats_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(task_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(task_rows)

    quantiles_path = out_dir / "positive_proximity_quantiles.tsv"
    with quantiles_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["quantile", "citation_proximity"])
        for quantile, value in zip(requested_quantiles, quantile_values):
            writer.writerow([f"{quantile:.8g}", f"{float(value):.12g}"])

    summary = {
        "graph_dir": str(graph_dir),
        "train_jsonl": str(train_path),
        "tasks": task_count,
        "candidate_authors": len(graph_author_ids),
        "eligible_task_candidate_pairs": eligible_pair_count,
        "positive_proximity_pairs": int(values.size),
        "zero_proximity_pairs": int(eligible_pair_count - values.size),
        "positive_pair_fraction": float(values.size / eligible_pair_count),
        "quantile_rule": "positive_only",
        "quantile": args.quantile,
        "delta": delta,
        "weight_parameters": {
            "w_near": args.w_near,
            "w_far": args.w_far,
            "prox_beta": args.prox_beta,
            "prox_bias": args.prox_bias,
        },
        "positive_weight_mean": float(weights.mean()),
        "positive_weight_min": float(weights.min()),
        "positive_weight_max": float(weights.max()),
        "zero_proximity_weight": float(
            reliability_weight(
                np.asarray([0.0], dtype=np.float64),
                delta,
                args.w_near,
                args.w_far,
                args.prox_beta,
                args.prox_bias,
            )[0]
        ),
        "task_stats_tsv": str(task_stats_path),
        "quantiles_tsv": str(quantiles_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"tasks={task_count}")
    print(f"candidate_authors={len(graph_author_ids)}")
    print(f"positive_pairs={values.size}")
    print(f"delta={delta:.17g}")
    print(f"out_dir={out_dir}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
