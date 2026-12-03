#!/usr/bin/env python3
"""Build the all-split USPTO history text union and seed completed embeddings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.uspto_history_embeddings import merge_history_texts, seed_embedding_matrix


DEFAULT_DATASET_DIR = Path("outputs/uspto_role_temporal_splits_with_abstracts")
DEFAULT_INPUTS = [
    DEFAULT_DATASET_DIR / "history_pre_2018/history_patent_texts.jsonl",
    DEFAULT_DATASET_DIR / "history_pre_2019/history_patent_texts.jsonl",
]
DEFAULT_OUT_DIR = DEFAULT_DATASET_DIR / "history_embeddings_openai"
DEFAULT_SEED_DIR = Path(
    "outputs/uspto_teamformationdata_test_2019/expert_history_inputs"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-jsonl",
        action="append",
        default=[],
        help="History text JSONL; repeat in desired first-seen order.",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--seed-ids",
        default=str(DEFAULT_SEED_DIR / "history_paper_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--seed-embeddings",
        default=str(DEFAULT_SEED_DIR / "history_paper_embeddings.npy"),
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Prepare only the merged JSONL and do not create an embedding matrix.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace generated union/manifest/matrix outputs if they exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = [Path(path) for path in args.input_jsonl] or DEFAULT_INPUTS
    out_dir = Path(args.out_dir)
    union_jsonl = out_dir / "history_paper_texts.jsonl"
    output_npy = out_dir / "history_paper_embeddings.npy"
    manifest_path = out_dir / "history_embedding_input_manifest.json"

    planned_outputs = [union_jsonl, manifest_path]
    if not args.no_seed:
        planned_outputs.append(output_npy)
    existing = [path for path in planned_outputs if path.exists()]
    if existing and not args.force:
        formatted = "\n".join(str(path) for path in existing)
        raise SystemExit(f"Refusing to replace existing outputs; use --force:\n{formatted}")

    out_dir.mkdir(parents=True, exist_ok=True)
    merge_stats = merge_history_texts(input_paths, union_jsonl)
    manifest = {"merge": merge_stats}

    if not args.no_seed:
        manifest["seed"] = seed_embedding_matrix(
            union_jsonl=union_jsonl,
            output_npy=output_npy,
            seed_ids_tsv=Path(args.seed_ids),
            seed_embeddings_npy=Path(args.seed_embeddings),
        )

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

