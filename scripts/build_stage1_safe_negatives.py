#!/usr/bin/env python3
"""Precompute reliable negative authors for weak Stage-1 training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage1 import TAXONOMY_EDGES, canonical_train_paths, paths_from_args
from src.stage1_smoke_training import (
    CitationProximityWeights,
    Stage1Dataset,
    Stage1Paths,
    Stage1LossComputer,
    Stage1Task,
    TrainConfig,
    extract_author_ids,
)

MIN_TREE_TRAIN = Path("outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini")


def path_args(prefix: str, defaults: Stage1Paths, parser: argparse.ArgumentParser) -> None:
    parser.add_argument(f"--{prefix}-sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(f"--{prefix}-role-descriptions-jsonl", default=str(defaults.role_descriptions_jsonl))
    parser.add_argument(f"--{prefix}-role-ids-tsv", default=str(defaults.role_ids_tsv))
    parser.add_argument(f"--{prefix}-role-embeddings", default=str(defaults.role_embeddings_npy))
    parser.add_argument(f"--{prefix}-history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument(f"--{prefix}-history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument(f"--{prefix}-history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument(f"--{prefix}-history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument(f"--{prefix}-expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument(f"--{prefix}-fos-map-tsv", default=str(defaults.fos_map_tsv))


def default_train_paths() -> Stage1Paths:
    base = canonical_train_paths()
    return Stage1Paths(
        sample_jsonl=base.sample_jsonl,
        role_descriptions_jsonl=MIN_TREE_TRAIN / "stage1_task_node_role_descriptions.jsonl",
        role_ids_tsv=MIN_TREE_TRAIN / "role_description_embedding_ids.tsv",
        role_embeddings_npy=MIN_TREE_TRAIN / "role_description_embeddings.npy",
        history_author_papers_tsv=base.history_author_papers_tsv,
        history_ids_tsv=base.history_ids_tsv,
        history_embeddings_npy=base.history_embeddings_npy,
        history_paper_fos_weights_tsv=base.history_paper_fos_weights_tsv,
        expert_profile_dir=base.expert_profile_dir,
        fos_map_tsv=base.fos_map_tsv,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    path_args("train", default_train_paths(), parser)
    parser.add_argument("--out-tsv", required=True)
    parser.add_argument("--citation-graph-dir", required=True)
    parser.add_argument("--taxonomy-edges", default=str(TAXONOMY_EDGES))
    parser.add_argument("--node-link-mode", choices=("direct", "minimal_tree"), default="minimal_tree")
    parser.add_argument("--node-weight-mode", choices=("unweighted", "weighted"), default="unweighted")
    parser.add_argument("--max-train-papers", type=int, default=0)
    parser.add_argument("--filter-mode", choices=("strict", "citation_only"), default="strict")
    parser.add_argument("--global-negative-sample-size", type=int, default=128)
    parser.add_argument("--safe-negative-pool-multiplier", type=int, default=16)
    parser.add_argument("--safe-negative-raw-threshold", type=float, default=0.2)
    parser.add_argument("--prox-threshold", type=float, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_sample_tasks(sample_jsonl: Path, max_papers: int = 0) -> list[Stage1Task]:
    tasks: list[Stage1Task] = []
    for row in iter_jsonl(sample_jsonl):
        paper_id = str(row.get("id") or row.get("paper_id") or "")
        author_ids = extract_author_ids(row)
        if not paper_id or not author_ids:
            continue
        tasks.append(
            Stage1Task(
                paper_id=paper_id,
                author_ids=author_ids,
                role_record_ids=[],
                node_ids=[],
                node_names=[],
            )
        )
        if max_papers > 0 and len(tasks) >= max_papers:
            break
    return tasks


def sample_candidate_author_ids(
    task: Stage1Task,
    author_pool: list[str],
    sample_size: int,
    seed: int,
) -> list[str]:
    gold = set(task.author_ids)
    eligible_count = max(0, len(author_pool) - len(gold))
    if eligible_count == 0:
        return []
    if sample_size <= 0 or sample_size >= eligible_count:
        return [author_id for author_id in author_pool if author_id not in gold]
    key = f"{seed}\t{task.paper_id}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="big", signed=False))
    if sample_size * 2 >= eligible_count:
        eligible = [author_id for author_id in author_pool if author_id not in gold]
        rng.shuffle(eligible)
        return eligible[:sample_size]
    selected: list[str] = []
    seen: set[str] = set()
    while len(selected) < sample_size:
        author_id = author_pool[rng.randrange(len(author_pool))]
        if author_id in gold or author_id in seen:
            continue
        seen.add(author_id)
        selected.append(author_id)
    return selected


def write_citation_only_negatives(args: argparse.Namespace, train_paths: Stage1Paths) -> None:
    print("loading_train_tasks=1", flush=True)
    tasks = load_sample_tasks(train_paths.sample_jsonl, args.max_train_papers)
    author_pool = sorted({author_id for task in tasks for author_id in task.author_ids})
    print(f"train_tasks={len(tasks)} train_authors={len(author_pool)}", flush=True)
    print("loading_citation_graph=1", flush=True)
    citation_weights = CitationProximityWeights(Path(args.citation_graph_dir), relevant_author_ids=author_pool)

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    pool_size = int(args.global_negative_sample_size) * max(1, int(args.safe_negative_pool_multiplier))
    with out_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "paper_id",
            "negative_author_id",
            "rank",
            "citation_prox",
            "raw_max_similarity",
            "taxonomy_disjoint",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for idx, task in enumerate(tasks, start=1):
            candidates = sample_candidate_author_ids(task, author_pool, pool_size, args.seed)
            rows = [
                (citation_weights.prox(author_id, task.author_ids), author_id)
                for author_id in candidates
            ]
            strict = sorted((row for row in rows if row[0] <= args.prox_threshold), key=lambda x: x[0])
            if len(strict) < args.global_negative_sample_size:
                seen = {author_id for _, author_id in strict}
                for prox, author_id in sorted(rows, key=lambda x: x[0]):
                    if author_id in seen:
                        continue
                    strict.append((prox, author_id))
                    seen.add(author_id)
                    if len(strict) >= args.global_negative_sample_size:
                        break
            for rank, (prox, author_id) in enumerate(strict[: args.global_negative_sample_size], start=1):
                writer.writerow(
                    {
                        "paper_id": task.paper_id,
                        "negative_author_id": author_id,
                        "rank": rank,
                        "citation_prox": f"{prox:.8g}",
                        "raw_max_similarity": "",
                        "taxonomy_disjoint": "",
                    }
                )
                total_rows += 1
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(f"processed_tasks={idx} safe_negative_rows={total_rows}", flush=True)
    print(f"wrote={out_path} tasks={len(tasks)} rows={total_rows}", flush=True)


def main() -> None:
    args = parse_args()
    train_paths = paths_from_args(args, "train")
    if args.filter_mode == "citation_only":
        write_citation_only_negatives(args, train_paths)
        return

    print("loading_train_dataset=1", flush=True)
    dataset = Stage1Dataset(
        train_paths,
        max_papers=args.max_train_papers,
        node_link_mode=args.node_link_mode,
        node_weight_mode=args.node_weight_mode,
        taxonomy_edges=Path(args.taxonomy_edges),
    )
    print(
        f"train_tasks={len(dataset.tasks)} train_authors={len(dataset.author_ids)} input_dim={dataset.input_dim}",
        flush=True,
    )
    print("loading_citation_graph=1", flush=True)
    citation_weights = CitationProximityWeights(Path(args.citation_graph_dir), relevant_author_ids=dataset.author_ids)
    config = TrainConfig(
        negative_mode="v5",
        negative_pool_mode="global",
        global_negative_sample_size=args.global_negative_sample_size,
        safe_negative_pool_multiplier=args.safe_negative_pool_multiplier,
        safe_negative_raw_threshold=args.safe_negative_raw_threshold,
        prox_threshold=args.prox_threshold,
        seed=args.seed,
    )
    loss_computer = Stage1LossComputer(dataset, config, torch.device("cpu"), citation_weights)

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    with out_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "paper_id",
            "negative_author_id",
            "rank",
            "citation_prox",
            "raw_max_similarity",
            "taxonomy_disjoint",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for idx, task in enumerate(dataset.tasks, start=1):
            negatives = loss_computer.safe_negative_author_ids(task)
            for rank, author_id in enumerate(negatives, start=1):
                is_disjoint = not loss_computer.author_has_task_node_overlap(author_id, task.node_ids)
                raw_sim = -1.0 if is_disjoint else loss_computer.max_raw_similarity_to_task(task, author_id)
                writer.writerow(
                    {
                        "paper_id": task.paper_id,
                        "negative_author_id": author_id,
                        "rank": rank,
                        "citation_prox": f"{citation_weights.prox(author_id, task.author_ids):.8g}",
                        "raw_max_similarity": f"{raw_sim:.8g}",
                        "taxonomy_disjoint": int(is_disjoint),
                    }
                )
                total_rows += 1
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(f"processed_tasks={idx} safe_negative_rows={total_rows}", flush=True)
    print(f"wrote={out_path} tasks={len(dataset.tasks)} rows={total_rows}", flush=True)


if __name__ == "__main__":
    main()
