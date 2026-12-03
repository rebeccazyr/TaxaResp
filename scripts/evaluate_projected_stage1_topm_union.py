#!/usr/bin/env python3
"""Evaluate a trained Stage-1 projector on DBLP or USPTO Top-M node unions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_trained_topm_union import load_model
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (
    MinimalTreeResolver,
    load_child_to_parents,
)
from scripts.evaluate_untrained_taxonomy_topm_union import evaluate_split, write_tsv
from src.stage1_smoke_training import (
    Stage1Paths,
    extract_author_ids,
    iter_jsonl,
    load_tasks,
)
from src.uspto_role_retrieval import cpc_child_to_parents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dblp", "uspto"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample-jsonl", required=True)
    parser.add_argument("--candidate-pool-sample-jsonl", required=True)
    parser.add_argument("--role-descriptions-jsonl", required=True)
    parser.add_argument("--role-ids-tsv", required=True)
    parser.add_argument("--role-embeddings", required=True)
    parser.add_argument("--history-author-papers-tsv", required=True)
    parser.add_argument("--history-ids-tsv", required=True)
    parser.add_argument("--history-embeddings", required=True)
    parser.add_argument("--history-paper-node-weights-tsv", required=True)
    parser.add_argument("--fos-map-tsv", default="")
    parser.add_argument("--taxonomy-edges", default="")
    parser.add_argument("--m-grid", default="1,3,5,10,20,50")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def load_direct_node_ids(path: Path) -> set[str]:
    node_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            node_id = str(row.get("fos_id") or row.get("node_id") or "").strip()
            if node_id:
                node_ids.add(node_id)
    return node_ids


def main() -> None:
    args = parse_args()
    sample_path = Path(args.sample_jsonl)
    role_path = Path(args.role_descriptions_jsonl)
    history_weights_path = Path(args.history_paper_node_weights_tsv)
    paths = Stage1Paths(
        sample_jsonl=sample_path,
        role_descriptions_jsonl=role_path,
        role_ids_tsv=Path(args.role_ids_tsv),
        role_embeddings_npy=Path(args.role_embeddings),
        history_author_papers_tsv=Path(args.history_author_papers_tsv),
        history_ids_tsv=Path(args.history_ids_tsv),
        history_embeddings_npy=Path(args.history_embeddings),
        history_paper_fos_weights_tsv=history_weights_path,
        expert_profile_dir=Path(""),
        fos_map_tsv=Path(args.fos_map_tsv) if args.fos_map_tsv else Path(""),
    )
    name_to_node_id = {}
    if args.fos_map_tsv:
        from src.stage1_smoke_training import load_fos_name_to_id

        name_to_node_id = load_fos_name_to_id(Path(args.fos_map_tsv))
    tasks = load_tasks(
        sample_path,
        role_path,
        name_to_node_id,
        max_papers=args.max_papers,
    )
    if not tasks:
        raise ValueError("no tasks matched the role-description records")

    candidate_author_ids = sorted(
        {
            author_id
            for row in iter_jsonl(Path(args.candidate_pool_sample_jsonl))
            for author_id in extract_author_ids(row)
        }
    )
    if not candidate_author_ids:
        raise ValueError("candidate expert pool is empty")

    if args.dataset == "dblp":
        if not args.taxonomy_edges:
            raise ValueError("--taxonomy-edges is required for DBLP")
        child_to_parents = load_child_to_parents(Path(args.taxonomy_edges))
        resolver_source = str(args.taxonomy_edges)
    else:
        direct_node_ids = load_direct_node_ids(history_weights_path)
        direct_node_ids.update(
            node_id
            for task in tasks
            for node_id in task.node_ids
            if node_id != "__root__" and not node_id.startswith("cpc::")
        )
        child_to_parents = cpc_child_to_parents(direct_node_ids)
        resolver_source = "generated from USPTO direct CPC codes"
    resolver = MinimalTreeResolver(child_to_parents)

    device = torch.device(args.device)
    input_dim = int(np.load(paths.role_embeddings_npy, mmap_mode="r").shape[1])
    model = load_model(Path(args.checkpoint), input_dim, device)
    m_grid = [int(value) for value in str(args.m_grid).split(",") if value.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = evaluate_split(
        split_name="official_test",
        paths=paths,
        tasks=tasks,
        out_dir=out_dir,
        link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        ancestor_resolver=resolver,
        m_grid=m_grid,
        candidate_author_ids=candidate_author_ids,
        projection_model=model,
        projection_device=device,
    )
    write_tsv(out_dir / "topm_union_summary.tsv", list(summary.values()))
    config = {
        "dataset": args.dataset,
        "space": "stage1_projected_text_embedding_3_small",
        "checkpoint": args.checkpoint,
        "device": args.device,
        "protocol": "projected_max_weighted_minimal_tree_topm_node_union",
        "sample_jsonl": str(sample_path),
        "candidate_pool_sample_jsonl": args.candidate_pool_sample_jsonl,
        "candidate_experts": len(candidate_author_ids),
        "evaluated_tasks": len(tasks),
        "role_descriptions_jsonl": str(role_path),
        "role_ids_tsv": args.role_ids_tsv,
        "role_embeddings": args.role_embeddings,
        "history_author_papers_tsv": args.history_author_papers_tsv,
        "history_ids_tsv": args.history_ids_tsv,
        "history_embeddings": args.history_embeddings,
        "history_paper_node_weights_tsv": str(history_weights_path),
        "resolver_source": resolver_source,
        "taxonomy_child_count": len(child_to_parents),
        "m_grid": m_grid,
        "summary": summary,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
