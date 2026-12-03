#!/usr/bin/env python3
"""Train a Stage-2 taxonomy edge-cut classifier from oracle teacher labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage2_cut_training import Stage2CutConfig, Stage2CutPaths, train_stage2_cut_classifier


GPT5_MINI_MIN_TREE_TRAIN = Path("outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_v3_retrieval_gpt5mini")
TEACHER_LABELS_TRAIN = Path("outputs/bruteforce_teacher_labels/minimal_tree_train_5000_gpt5mini_untrained")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_TRAIN / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embeddings.npy"))
    parser.add_argument("--edge-labels-tsv", default=str(TEACHER_LABELS_TRAIN / "edge_labels.tsv"))
    parser.add_argument("--dev-role-descriptions-jsonl", default="")
    parser.add_argument("--dev-role-ids-tsv", default="")
    parser.add_argument("--dev-role-embeddings", default="")
    parser.add_argument("--dev-edge-labels-tsv", default="")
    parser.add_argument(
        "--out-dir",
        default="outputs/stage2_training/hybrid_tree_train5000_gpt5mini_untrained_v1",
    )

    parser.add_argument(
        "--model-type",
        choices=(
            "edge_mlp_clean",
            "tree_context_clean",
            "hybrid_tree_clean",
            "hybrid_tree",
            "tree_passing",
            "mlp",
        ),
        default="hybrid_tree",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--tree-passes", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help=(
            "Number of whole paper trees per batch for clean/tree models; "
            "number of edges for the legacy mlp."
        ),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--dev-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-edges", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--eval-train-each-epoch",
        action="store_true",
        help="Also score the full train split after every epoch; disabled by default for faster tree training.",
    )
    parser.add_argument(
        "--count-loss-weight",
        type=float,
        default=0.0,
        help="Tree-level expected cut-count auxiliary loss weight; set 0 for the original objective.",
    )
    return parser.parse_args()


def missing_paths(paths: Stage2CutPaths) -> list[str]:
    return [f"{name}: {path}" for name, path in paths.__dict__.items() if not Path(path).exists()]


def main() -> None:
    args = parse_args()
    paths = Stage2CutPaths(
        role_descriptions_jsonl=Path(args.role_descriptions_jsonl),
        role_ids_tsv=Path(args.role_ids_tsv),
        role_embeddings_npy=Path(args.role_embeddings),
        edge_labels_tsv=Path(args.edge_labels_tsv),
    )
    missing = missing_paths(paths)
    dev_values = (
        args.dev_role_descriptions_jsonl,
        args.dev_role_ids_tsv,
        args.dev_role_embeddings,
        args.dev_edge_labels_tsv,
    )
    if any(dev_values) and not all(dev_values):
        print("explicit_dev_split_requires_all_four_dev_paths=1", file=sys.stderr)
        raise SystemExit(2)
    dev_paths = (
        Stage2CutPaths(
            role_descriptions_jsonl=Path(args.dev_role_descriptions_jsonl),
            role_ids_tsv=Path(args.dev_role_ids_tsv),
            role_embeddings_npy=Path(args.dev_role_embeddings),
            edge_labels_tsv=Path(args.dev_edge_labels_tsv),
        )
        if all(dev_values)
        else None
    )
    if dev_paths is not None:
        missing.extend(missing_paths(dev_paths))
    if missing:
        print("missing_required_stage2_artifacts=1", file=sys.stderr)
        for item in missing:
            print(item, file=sys.stderr)
        raise SystemExit(2)

    config = Stage2CutConfig(
        model_type=args.model_type,
        hidden_dim=args.hidden_dim,
        tree_passes=args.tree_passes,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        dev_frac=args.dev_frac,
        seed=args.seed,
        device=args.device,
        max_edges=args.max_edges,
        threshold=args.threshold,
        eval_train_each_epoch=args.eval_train_each_epoch,
        count_loss_weight=args.count_loss_weight,
    )
    summary = train_stage2_cut_classifier(paths, config, Path(args.out_dir), dev_paths=dev_paths)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
