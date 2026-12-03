#!/usr/bin/env python3
"""Select a DBLP or USPTO Stage-1 projector on validation Top-M recall."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_projected_stage1_topm_union import load_direct_node_ids
from scripts.evaluate_stage1_trained_topm_union import load_model
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
)
from scripts.evaluate_untrained_taxonomy_topm_union import evaluate_split
from src.stage1_smoke_training import (
    Stage1Paths,
    extract_author_ids,
    iter_jsonl,
    load_tasks,
)
from src.uspto_role_retrieval import cpc_child_to_parents


def parse_int_grid(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("grid must contain at least one integer")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("grid values must be unique")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dblp", "uspto"), required=True)
    parser.add_argument("--checkpoint-dir", required=True)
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
    parser.add_argument(
        "--m-grid",
        type=parse_int_grid,
        default=parse_int_grid("1,3,5,10,20,50"),
    )
    parser.add_argument(
        "--selection-m-grid",
        type=parse_int_grid,
        default=parse_int_grid("1,3,5,10"),
        help="Validation micro-recall budgets averaged to select one checkpoint.",
    )
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--expert-profile-mode",
        choices=("node_conditioned", "global"),
        default="node_conditioned",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not set(args.selection_m_grid).issubset(args.m_grid):
        raise SystemExit("--selection-m-grid must be a subset of --m-grid")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    if not checkpoints:
        raise SystemExit(f"no epoch checkpoints found under {checkpoint_dir}")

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
        raise ValueError("no validation tasks matched the role-description records")

    candidate_author_ids = sorted(
        {
            author_id
            for row in iter_jsonl(Path(args.candidate_pool_sample_jsonl))
            for author_id in extract_author_ids(row)
        }
    )
    if not candidate_author_ids:
        raise ValueError("validation candidate expert pool is empty")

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

    print("building_validation_expert_node_index=1", flush=True)
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
        candidate_author_ids=candidate_author_ids,
        expert_profile_mode=args.expert_profile_mode,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    input_dim = int(np.load(paths.role_embeddings_npy, mmap_mode="r").shape[1])
    epoch_rows: list[dict[str, object]] = []
    for checkpoint_path in checkpoints:
        epoch = int(checkpoint_path.stem.rsplit("_", 1)[-1])
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        checkpoint_config = checkpoint.get("config") or {}
        trained_weight_mode = str(checkpoint_config.get("node_weight_mode") or "")
        if trained_weight_mode and trained_weight_mode != "max_weighted":
            raise ValueError(
                f"{checkpoint_path} was trained with "
                f"node_weight_mode={trained_weight_mode}, expected max_weighted"
            )
        trained_profile_mode = str(
            checkpoint_config.get("expert_profile_mode") or "node_conditioned"
        )
        if trained_profile_mode != args.expert_profile_mode:
            raise ValueError(
                f"{checkpoint_path} was trained with "
                f"expert_profile_mode={trained_profile_mode}, expected "
                f"{args.expert_profile_mode}"
            )
        model = load_model(checkpoint_path, input_dim, device)
        print(f"evaluating_validation_epoch={epoch}", flush=True)
        summary = evaluate_split(
            split_name="validation",
            paths=paths,
            tasks=tasks,
            out_dir=out_dir / f"epoch_{epoch:04d}",
            link_mode="minimal_tree",
            node_weight_mode="max_weighted",
            ancestor_resolver=resolver,
            m_grid=args.m_grid,
            candidate_author_ids=candidate_author_ids,
            projection_model=model,
            projection_device=device,
            assigner=assigner,
        )
        recalls = {m: float(summary[m]["micro_recall"]) for m in args.m_grid}
        macro_recalls = {m: float(summary[m]["macro_recall"]) for m in args.m_grid}
        row: dict[str, object] = {
            "epoch": epoch,
            "checkpoint": str(checkpoint_path),
            "selection_mean_micro_recall": float(
                np.mean([recalls[m] for m in args.selection_m_grid])
            ),
            "selection_mean_macro_recall": float(
                np.mean([macro_recalls[m] for m in args.selection_m_grid])
            ),
        }
        for m in args.m_grid:
            row[f"micro_recall_m{m}"] = recalls[m]
            row[f"macro_recall_m{m}"] = macro_recalls[m]
            row[f"avg_pred_size_m{m}"] = float(summary[m]["avg_pred_size"])
        epoch_rows.append(row)
        write_tsv(out_dir / "validation_epoch_metrics.tsv", epoch_rows)

    best = max(
        epoch_rows,
        key=lambda row: (
            float(row["selection_mean_micro_recall"]),
            -int(row["epoch"]),
        ),
    )
    selection = {
        "dataset": args.dataset,
        "selection_split": "validation_2018_500",
        "selection_metric": "mean_micro_recall",
        "selection_m_grid": args.selection_m_grid,
        "tie_break": "earliest_epoch",
        "best_epoch": int(best["epoch"]),
        "best_checkpoint": str(best["checkpoint"]),
        "best_selection_mean_micro_recall": float(
            best["selection_mean_micro_recall"]
        ),
        "best_selection_mean_macro_recall": float(
            best["selection_mean_macro_recall"]
        ),
        "evaluated_epochs": [int(row["epoch"]) for row in epoch_rows],
    }
    (out_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "checkpoint_dir": str(checkpoint_dir),
                "out_dir": str(out_dir),
                "sample_jsonl": str(sample_path),
                "candidate_pool_sample_jsonl": args.candidate_pool_sample_jsonl,
                "role_descriptions_jsonl": str(role_path),
                "role_ids_tsv": args.role_ids_tsv,
                "role_embeddings": args.role_embeddings,
                "history_author_papers_tsv": args.history_author_papers_tsv,
                "history_ids_tsv": args.history_ids_tsv,
                "history_embeddings": args.history_embeddings,
                "history_paper_node_weights_tsv": str(history_weights_path),
                "fos_map_tsv": args.fos_map_tsv,
                "resolver_source": resolver_source,
                "m_grid": args.m_grid,
                "expert_profile_mode": args.expert_profile_mode,
                "selection_m_grid": args.selection_m_grid,
                "device": args.device,
                "max_papers": args.max_papers,
                "evaluated_tasks": len(tasks),
                "candidate_experts": len(candidate_author_ids),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
