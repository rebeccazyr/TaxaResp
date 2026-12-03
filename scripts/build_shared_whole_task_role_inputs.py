#!/usr/bin/env python3
"""Build role inputs where each task node reuses its whole-task root vector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.representation_ablations import (  # noqa: E402
    SPLIT_MANIFEST,
    build_shared_whole_task_role_split,
)


DEFAULT_SOURCE = ROOT / "outputs/dblp_role_descriptions_gpt5mini_grounded_ancestor_owned"
DEFAULT_OUT = ROOT / "outputs/dblp_role_descriptions_gpt5mini_shared_whole_task_role"
DEFAULT_SPLITS = (
    "train_5000",
    "validation_2018_500",
    "test_2019_500_hist_ge5",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="Comma-separated role split directories.",
    )
    parser.add_argument("--chunk-size", type=int, default=8192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = [value.strip() for value in args.splits.split(",") if value.strip()]
    if not splits:
        raise SystemExit("--splits must contain at least one directory")
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive")

    manifests = []
    for split in splits:
        out_dir = args.out_root / split
        split_manifest = out_dir / SPLIT_MANIFEST
        if split_manifest.is_file():
            manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
            if not (
                manifest.get("all_rows_equal_task_root")
                and manifest.get("role_jsonl_byte_identical")
                and manifest.get("role_ids_byte_identical")
                and manifest.get("source_structure_sha256")
                == manifest.get("output_structure_sha256")
            ):
                raise ValueError(f"incomplete or invalid existing manifest: {split_manifest}")
            print(f"skip_complete_split={split} manifest={split_manifest}")
        else:
            manifest = build_shared_whole_task_role_split(
                args.source_root / split,
                out_dir,
                chunk_size=args.chunk_size,
            )
            print(
                f"built_split={split} rows={manifest['rows']} "
                f"tasks={manifest['tasks']} out={out_dir}"
            )
        manifests.append({"split": split, **manifest})

    combined = {
        "representation_ablation": "shared_whole_task_role",
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "splits": manifests,
        "total_rows": sum(int(row["rows"]) for row in manifests),
        "total_tasks": sum(int(row["tasks"]) for row in manifests),
        "tree_preservation_audited": all(
            row["source_structure_sha256"] == row["output_structure_sha256"]
            for row in manifests
        ),
        "evaluation_policy": (
            "Use the unchanged full-model node-level authority evaluator for "
            "Functional Coverage and Owner Fit."
        ),
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    combined_path = args.out_root / SPLIT_MANIFEST
    combined_path.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"shared_whole_task_role_inputs_complete={combined_path}")


if __name__ == "__main__":
    main()

