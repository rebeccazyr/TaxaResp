#!/usr/bin/env python3
"""Build a deterministic per-epoch V7 negative-sampling schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_smoke_training import (
    CitationProximityWeights,
    deterministic_global_negative_sample,
    extract_author_ids,
    iter_jsonl,
    stable_inverse_logistic,
)


DEFAULT_TRAIN_JSONL = Path(
    "outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/"
    "train_5000.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN_JSONL))
    parser.add_argument("--citation-graph-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--prox-threshold", type=float, required=True)
    parser.add_argument("--w-near", type=float, default=0.1)
    parser.add_argument("--w-far", type=float, default=1.0)
    parser.add_argument("--prox-beta", type=float, default=5.0)
    parser.add_argument("--prox-bias", type=float, default=1.0)
    parser.add_argument("--progress-every", type=int, default=250)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reliability_weight(
    proximity: float,
    delta: float,
    w_near: float,
    w_far: float,
    beta: float,
    bias: float,
) -> float:
    normalized = proximity / max(float(delta), 1e-12)
    reliability = stable_inverse_logistic(beta * (normalized - bias))
    return w_near + (w_far - w_near) * reliability


def load_tasks(path: Path) -> list[tuple[str, list[str]]]:
    tasks: list[tuple[str, list[str]]] = []
    seen_papers: set[str] = set()
    for row in iter_jsonl(path):
        paper_id = str(row.get("paper_id") or row.get("id") or "")
        author_ids = list(dict.fromkeys(extract_author_ids(row)))
        if not paper_id or not author_ids:
            continue
        if paper_id in seen_papers:
            raise ValueError(f"duplicate paper id in training JSONL: {paper_id}")
        seen_papers.add(paper_id)
        tasks.append((paper_id, author_ids))
    return tasks


def load_graph_author_ids(path: Path) -> list[str]:
    author_ids: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        header = next(f).rstrip("\n").split("\t")
        author_idx = header.index("author_id")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            author_ids.append(parts[author_idx])
    return author_ids


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.sample_size <= 0:
        raise SystemExit("--sample-size must be positive")
    if args.prox_threshold <= 0.0 or not math.isfinite(args.prox_threshold):
        raise SystemExit("--prox-threshold must be finite and positive")

    train_path = Path(args.train_jsonl)
    graph_dir = Path(args.citation_graph_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(train_path)
    paper_ids = [paper_id for paper_id, _ in tasks]
    author_ids = sorted(
        {
            author_id
            for _, task_author_ids in tasks
            for author_id in task_author_ids
        }
    )
    graph_author_ids = load_graph_author_ids(graph_dir / "nodes.tsv")
    if set(graph_author_ids) != set(author_ids):
        missing = set(author_ids) - set(graph_author_ids)
        extra = set(graph_author_ids) - set(author_ids)
        raise ValueError(
            f"graph/train author pools differ: missing={len(missing)} extra={len(extra)}"
        )
    if args.sample_size >= len(author_ids):
        raise ValueError("sample size must be smaller than the author pool")

    print(
        f"tasks={len(tasks)} authors={len(author_ids)} "
        f"epochs={args.epochs} sample_size={args.sample_size}",
        flush=True,
    )
    print("loading_citation_graph=1", flush=True)
    citation_weights = CitationProximityWeights(
        graph_dir,
        relevant_author_ids=author_ids,
    )
    author_to_index = {author_id: idx for idx, author_id in enumerate(author_ids)}

    shape = (args.epochs, len(tasks), args.sample_size)
    negative_author_indices = np.empty(shape, dtype=np.int32)
    citation_proximities = np.empty(shape, dtype=np.float32)
    reliability_weights = np.empty(shape, dtype=np.float32)

    total_rows = args.epochs * len(tasks)
    completed_rows = 0
    for epoch_idx in range(args.epochs):
        sample_round = epoch_idx + 1
        for task_idx, (paper_id, gold_author_ids) in enumerate(tasks):
            sampled = deterministic_global_negative_sample(
                author_ids,
                gold_author_ids,
                args.sample_size,
                seed=args.seed,
                sample_round=sample_round,
                paper_id=paper_id,
            )
            if len(sampled) != args.sample_size:
                raise ValueError(
                    f"paper {paper_id} epoch {sample_round} produced "
                    f"{len(sampled)} negatives"
                )
            if len(set(sampled)) != len(sampled):
                raise ValueError(
                    f"paper {paper_id} epoch {sample_round} has duplicate negatives"
                )
            if set(sampled) & set(gold_author_ids):
                raise ValueError(
                    f"paper {paper_id} epoch {sample_round} includes a gold author"
                )

            for negative_idx, author_id in enumerate(sampled):
                proximity = citation_weights.prox(author_id, gold_author_ids)
                negative_author_indices[epoch_idx, task_idx, negative_idx] = author_to_index[
                    author_id
                ]
                citation_proximities[epoch_idx, task_idx, negative_idx] = proximity
                reliability_weights[epoch_idx, task_idx, negative_idx] = reliability_weight(
                    proximity,
                    args.prox_threshold,
                    args.w_near,
                    args.w_far,
                    args.prox_beta,
                    args.prox_bias,
                )

            completed_rows += 1
            if args.progress_every > 0 and completed_rows % args.progress_every == 0:
                print(
                    f"task_epoch_rows={completed_rows}/{total_rows} "
                    f"epoch={sample_round}",
                    flush=True,
                )

    schedule_path = out_dir / "negative_schedule.npz"
    np.savez_compressed(
        schedule_path,
        paper_ids=np.asarray(paper_ids),
        author_ids=np.asarray(author_ids),
        epoch_numbers=np.arange(1, args.epochs + 1, dtype=np.int16),
        seed=np.asarray(args.seed, dtype=np.int64),
        prox_threshold=np.asarray(args.prox_threshold, dtype=np.float64),
        w_near=np.asarray(args.w_near, dtype=np.float64),
        w_far=np.asarray(args.w_far, dtype=np.float64),
        prox_beta=np.asarray(args.prox_beta, dtype=np.float64),
        prox_bias=np.asarray(args.prox_bias, dtype=np.float64),
        negative_author_indices=negative_author_indices,
        citation_proximities=citation_proximities,
        reliability_weights=reliability_weights,
    )

    nonzero = citation_proximities > 0.0
    manifest = {
        "method": "v7_uniform_global_precomputed",
        "train_jsonl": str(train_path),
        "citation_graph_dir": str(graph_dir),
        "tasks": len(tasks),
        "candidate_authors": len(author_ids),
        "epochs": args.epochs,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "sampling": "uniform_without_replacement_excluding_gold_per_task_epoch",
        "sampling_seed_key": "sha256(seed, sample_round, paper_id)",
        "citation_filter": False,
        "prox_threshold": args.prox_threshold,
        "w_near": args.w_near,
        "w_far": args.w_far,
        "prox_beta": args.prox_beta,
        "prox_bias": args.prox_bias,
        "total_negative_draws": int(citation_proximities.size),
        "positive_proximity_draws": int(nonzero.sum()),
        "positive_proximity_fraction": float(nonzero.mean()),
        "proximity_mean": float(citation_proximities.mean()),
        "proximity_max": float(citation_proximities.max()),
        "reliability_weight_mean": float(reliability_weights.mean()),
        "positive_proximity_weight_mean": float(
            reliability_weights[nonzero].mean()
        )
        if nonzero.any()
        else None,
        "reliability_weight_min": float(reliability_weights.min()),
        "reliability_weight_max": float(reliability_weights.max()),
        "train_jsonl_sha256": sha256_file(train_path),
        "graph_nodes_sha256": sha256_file(graph_dir / "nodes.tsv"),
        "graph_edges_undirected_sha256": sha256_file(
            graph_dir / "edges_undirected.tsv"
        ),
        "schedule_npz": str(schedule_path),
        "schedule_npz_sha256": sha256_file(schedule_path),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"schedule={schedule_path}")
    print(f"manifest={manifest_path}")
    print(f"schedule_sha256={manifest['schedule_npz_sha256']}")


if __name__ == "__main__":
    main()
