#!/usr/bin/env python3
"""Build a deterministic fixed-budget V7 hard/uniform negative schedule."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_stage1_negative_schedule import (
    load_graph_author_ids,
    reliability_weight,
    sha256_file,
)
from scripts.train_stage1 import canonical_train_paths
from src.stage1_hard_negative_mining import (
    compose_hardmix_negative_sample,
    mine_balanced_untrained_hard_negatives,
)
from src.stage1_smoke_training import (
    CitationProximityWeights,
    Stage1Dataset,
    Stage1LossComputer,
    TrainConfig,
)

V3_TRAIN_ROLES = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--citation-graph-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--hard-count", type=int, default=32)
    parser.add_argument("--hard-per-node-top-m", type=int, default=8)
    parser.add_argument("--query-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--prox-threshold", type=float, required=True)
    parser.add_argument("--w-near", type=float, default=0.1)
    parser.add_argument("--w-far", type=float, default=1.0)
    parser.add_argument("--prox-beta", type=float, default=5.0)
    parser.add_argument("--prox-bias", type=float, default=1.0)
    parser.add_argument("--node-link-mode", choices=("direct", "minimal_tree"), default="minimal_tree")
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="max_weighted",
    )
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument(
        "--train-role-descriptions-jsonl",
        default=str(V3_TRAIN_ROLES / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument(
        "--train-role-ids-tsv",
        default=str(V3_TRAIN_ROLES / "role_description_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--train-role-embeddings",
        default=str(V3_TRAIN_ROLES / "role_description_embeddings.npy"),
    )
    parser.add_argument("--progress-every", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.sample_size <= 0:
        raise SystemExit("--sample-size must be positive")
    if args.hard_count < 0 or args.hard_count > args.sample_size:
        raise SystemExit("--hard-count must be in [0, sample-size]")
    if args.hard_per_node_top_m <= 0:
        raise SystemExit("--hard-per-node-top-m must be positive")
    if args.prox_threshold <= 0.0 or not math.isfinite(args.prox_threshold):
        raise SystemExit("--prox-threshold must be finite and positive")

    out_dir = Path(args.out_dir)
    graph_dir = Path(args.citation_graph_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_paths = replace(
        canonical_train_paths(),
        role_descriptions_jsonl=Path(args.train_role_descriptions_jsonl),
        role_ids_tsv=Path(args.train_role_ids_tsv),
        role_embeddings_npy=Path(args.train_role_embeddings),
    )
    print("loading_train_dataset=1", flush=True)
    dataset = Stage1Dataset(
        train_paths,
        node_link_mode=args.node_link_mode,
        node_weight_mode=args.node_weight_mode,
        taxonomy_edges=Path(args.taxonomy_edges),
    )
    print(
        f"train_tasks={len(dataset.tasks)} train_authors={len(dataset.author_ids)} "
        f"input_dim={dataset.input_dim}",
        flush=True,
    )

    graph_author_ids = load_graph_author_ids(graph_dir / "nodes.tsv")
    if set(graph_author_ids) != set(dataset.author_ids):
        missing = set(dataset.author_ids) - set(graph_author_ids)
        extra = set(graph_author_ids) - set(dataset.author_ids)
        raise ValueError(
            f"graph/train author pools differ: missing={len(missing)} extra={len(extra)}"
        )

    mining_config = TrainConfig(
        node_link_mode=args.node_link_mode,
        node_weight_mode=args.node_weight_mode,
        taxonomy_edges=args.taxonomy_edges,
        negative_pool_mode="untrained_topm",
        untrained_negative_top_m=args.hard_per_node_top_m,
        untrained_node_cache_size=1,
        author_node_cache_size=0,
    )
    loss_computer = Stage1LossComputer(
        dataset,
        mining_config,
        torch.device("cpu"),
        enable_precomputed_negative_schedule=False,
    )
    print("mining_frozen_embedding_hard_negatives=1", flush=True)
    hard_by_paper = mine_balanced_untrained_hard_negatives(
        loss_computer,
        dataset.tasks,
        per_node_top_m=args.hard_per_node_top_m,
        hard_count=args.hard_count,
        query_chunk_size=args.query_chunk_size,
        progress=lambda message: print(message, flush=True),
    )
    del loss_computer

    hard_counts = np.asarray(
        [len(hard_by_paper[task.paper_id]) for task in dataset.tasks],
        dtype=np.int32,
    )
    print(
        f"hard_candidates_min={int(hard_counts.min())} "
        f"hard_candidates_mean={float(hard_counts.mean()):.6f} "
        f"hard_candidates_max={int(hard_counts.max())} "
        f"hard_candidates_full={int((hard_counts == args.hard_count).sum())}",
        flush=True,
    )

    print("loading_citation_graph=1", flush=True)
    citation_weights = CitationProximityWeights(
        graph_dir,
        relevant_author_ids=dataset.author_ids,
    )
    author_to_index = {
        author_id: index for index, author_id in enumerate(dataset.author_ids)
    }
    shape = (args.epochs, len(dataset.tasks), args.sample_size)
    negative_author_indices = np.empty(shape, dtype=np.int32)
    negative_source_codes = np.empty(shape, dtype=np.uint8)
    citation_proximities = np.empty(shape, dtype=np.float32)
    reliability_weights = np.empty(shape, dtype=np.float32)

    total_rows = args.epochs * len(dataset.tasks)
    completed_rows = 0
    for epoch_index in range(args.epochs):
        sample_round = epoch_index + 1
        for task_index, task in enumerate(dataset.tasks):
            selected, sources = compose_hardmix_negative_sample(
                dataset.author_ids,
                task.author_ids,
                hard_by_paper[task.paper_id],
                total_size=args.sample_size,
                hard_count=args.hard_count,
                seed=args.seed,
                sample_round=sample_round,
                paper_id=task.paper_id,
            )
            for negative_index, (author_id, source) in enumerate(
                zip(selected, sources)
            ):
                proximity = citation_weights.prox(author_id, task.author_ids)
                negative_author_indices[
                    epoch_index,
                    task_index,
                    negative_index,
                ] = author_to_index[author_id]
                negative_source_codes[
                    epoch_index,
                    task_index,
                    negative_index,
                ] = source
                citation_proximities[
                    epoch_index,
                    task_index,
                    negative_index,
                ] = proximity
                reliability_weights[
                    epoch_index,
                    task_index,
                    negative_index,
                ] = reliability_weight(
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
        paper_ids=np.asarray([task.paper_id for task in dataset.tasks]),
        author_ids=np.asarray(dataset.author_ids),
        epoch_numbers=np.arange(1, args.epochs + 1, dtype=np.int16),
        seed=np.asarray(args.seed, dtype=np.int64),
        prox_threshold=np.asarray(args.prox_threshold, dtype=np.float64),
        w_near=np.asarray(args.w_near, dtype=np.float64),
        w_far=np.asarray(args.w_far, dtype=np.float64),
        prox_beta=np.asarray(args.prox_beta, dtype=np.float64),
        prox_bias=np.asarray(args.prox_bias, dtype=np.float64),
        hard_count=np.asarray(args.hard_count, dtype=np.int64),
        hard_per_node_top_m=np.asarray(args.hard_per_node_top_m, dtype=np.int64),
        negative_author_indices=negative_author_indices,
        negative_source_codes=negative_source_codes,
        citation_proximities=citation_proximities,
        reliability_weights=reliability_weights,
    )

    hard_mask = negative_source_codes == 1
    uniform_mask = ~hard_mask
    positive_mask = citation_proximities > 0.0

    def masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
        return float(values[mask].mean()) if bool(mask.any()) else None

    manifest = {
        "method": "v7_hardmix_precomputed",
        "train_paths": {
            key: str(value)
            for key, value in vars(train_paths).items()
        },
        "citation_graph_dir": str(graph_dir),
        "tasks": len(dataset.tasks),
        "candidate_authors": len(dataset.author_ids),
        "epochs": args.epochs,
        "sample_size": args.sample_size,
        "hard_count_target": args.hard_count,
        "uniform_count_target": args.sample_size - args.hard_count,
        "hard_per_node_top_m": args.hard_per_node_top_m,
        "hard_balancing": "rank_round_robin_across_task_nodes_unique",
        "hard_embedding_space": "frozen_raw_role_and_node_conditioned_expert_cosine",
        "hard_candidates_min": int(hard_counts.min()),
        "hard_candidates_mean": float(hard_counts.mean()),
        "hard_candidates_max": int(hard_counts.max()),
        "tasks_with_full_hard_count": int((hard_counts == args.hard_count).sum()),
        "seed": args.seed,
        "uniform_sampling": "without_replacement_excluding_gold_and_selected_hard_per_task_epoch",
        "sampling_seed_key": "sha256(seed, sample_round, paper_id)",
        "citation_filter": False,
        "prox_threshold": args.prox_threshold,
        "w_near": args.w_near,
        "w_far": args.w_far,
        "prox_beta": args.prox_beta,
        "prox_bias": args.prox_bias,
        "node_link_mode": args.node_link_mode,
        "node_weight_mode": args.node_weight_mode,
        "taxonomy_edges": args.taxonomy_edges,
        "total_negative_draws": int(citation_proximities.size),
        "hard_draws": int(hard_mask.sum()),
        "uniform_draws": int(uniform_mask.sum()),
        "positive_proximity_draws": int(positive_mask.sum()),
        "positive_proximity_fraction": float(positive_mask.mean()),
        "hard_positive_proximity_fraction": masked_mean(
            positive_mask.astype(np.float32),
            hard_mask,
        ),
        "uniform_positive_proximity_fraction": masked_mean(
            positive_mask.astype(np.float32),
            uniform_mask,
        ),
        "hard_proximity_mean": masked_mean(citation_proximities, hard_mask),
        "uniform_proximity_mean": masked_mean(citation_proximities, uniform_mask),
        "hard_reliability_weight_mean": masked_mean(
            reliability_weights,
            hard_mask,
        ),
        "uniform_reliability_weight_mean": masked_mean(
            reliability_weights,
            uniform_mask,
        ),
        "reliability_weight_min": float(reliability_weights.min()),
        "reliability_weight_max": float(reliability_weights.max()),
        "train_jsonl_sha256": sha256_file(train_paths.sample_jsonl),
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
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
