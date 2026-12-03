#!/usr/bin/env python3
"""Select a Stage-1 checkpoint using a fixed dev-only Top-M protocol."""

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

from scripts.evaluate_stage1_trained_topm_union import (
    MIN_TREE_DEV,
    TrainedTopMUnionEvaluator,
    evaluate_split,
    load_model,
    override_role_paths,
)
from scripts.train_stage1 import canonical_dev_paths
from src.stage1_smoke_training import Stage1Dataset, Stage1ProjectionModel


def parse_int_grid(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("grid must contain at least one integer")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("grid values must be unique")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--m-grid", type=parse_int_grid, default=parse_int_grid("1,3,5,10,20,50"))
    parser.add_argument(
        "--selection-m-grid",
        type=parse_int_grid,
        default=parse_int_grid("1,3,5,10"),
        help="Dev micro-recall budgets averaged to select one checkpoint.",
    )
    parser.add_argument("--node-link-mode", choices=("direct", "minimal_tree"), default="minimal_tree")
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="max_weighted",
    )
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument(
        "--dev-role-descriptions-jsonl",
        default=str(MIN_TREE_DEV / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--dev-role-ids-tsv", default=str(MIN_TREE_DEV / "role_description_embedding_ids.tsv"))
    parser.add_argument("--dev-role-embeddings", default=str(MIN_TREE_DEV / "role_description_embeddings.npy"))
    return parser.parse_args()


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def expert_projection_matches(
    model: Stage1ProjectionModel,
    reference_weight: torch.Tensor,
) -> bool:
    return torch.equal(model.expert_proj.weight.detach().cpu(), reference_weight)


def main() -> None:
    args = parse_args()
    if not set(args.selection_m_grid).issubset(args.m_grid):
        raise SystemExit("--selection-m-grid must be a subset of --m-grid")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    if not checkpoints:
        raise SystemExit(f"no epoch checkpoints found under {checkpoint_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dev_paths = override_role_paths(
        canonical_dev_paths(),
        args.dev_role_descriptions_jsonl,
        args.dev_role_ids_tsv,
        args.dev_role_embeddings,
    )
    print("loading_dev=1", flush=True)
    dataset = Stage1Dataset(
        dev_paths,
        max_papers=args.max_papers,
        node_link_mode=args.node_link_mode,
        node_weight_mode=args.node_weight_mode,
        taxonomy_edges=Path(args.taxonomy_edges),
    )

    evaluator: TrainedTopMUnionEvaluator | None = None
    reference_expert_weight: torch.Tensor | None = None
    epoch_rows: list[dict[str, object]] = []
    for checkpoint_path in checkpoints:
        epoch_text = checkpoint_path.stem.rsplit("_", 1)[-1]
        epoch = int(epoch_text)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        checkpoint_config = checkpoint.get("config") or {}
        trained_weight_mode = str(checkpoint_config.get("node_weight_mode") or "")
        if trained_weight_mode and trained_weight_mode != args.node_weight_mode:
            raise ValueError(
                f"{checkpoint_path} was trained with node_weight_mode={trained_weight_mode}, "
                f"but evaluation requested {args.node_weight_mode}"
            )
        model = load_model(checkpoint_path, dataset.input_dim, device)
        if reference_expert_weight is None:
            reference_expert_weight = model.expert_proj.weight.detach().cpu().clone()
        if evaluator is None or not expert_projection_matches(model, reference_expert_weight):
            evaluator = TrainedTopMUnionEvaluator(dataset, model, device)
        else:
            evaluator.set_model(model)

        epoch_out = out_dir / f"epoch_{epoch:04d}"
        print(f"evaluating_epoch={epoch}", flush=True)
        summary = evaluate_split(
            split_name="dev",
            dataset=dataset,
            model=model,
            device=device,
            out_dir=epoch_out,
            m_grid=args.m_grid,
            evaluator=evaluator,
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
        write_tsv(out_dir / "dev_epoch_metrics.tsv", epoch_rows)

    best = max(
        epoch_rows,
        key=lambda row: (float(row["selection_mean_micro_recall"]), -int(row["epoch"])),
    )
    selection = {
        "selection_split": "dev",
        "selection_metric": "mean_micro_recall",
        "selection_m_grid": args.selection_m_grid,
        "tie_break": "earliest_epoch",
        "best_epoch": int(best["epoch"]),
        "best_checkpoint": str(best["checkpoint"]),
        "best_selection_mean_micro_recall": float(best["selection_mean_micro_recall"]),
        "best_selection_mean_macro_recall": float(best["selection_mean_macro_recall"]),
        "evaluated_epochs": [int(row["epoch"]) for row in epoch_rows],
    }
    (out_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "checkpoint_dir": str(checkpoint_dir),
                "out_dir": str(out_dir),
                "m_grid": args.m_grid,
                "selection_m_grid": args.selection_m_grid,
                "node_link_mode": args.node_link_mode,
                "node_weight_mode": args.node_weight_mode,
                "taxonomy_edges": args.taxonomy_edges,
                "device": args.device,
                "max_papers": args.max_papers,
                "dev_paths": {key: str(value) for key, value in vars(dev_paths).items()},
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
