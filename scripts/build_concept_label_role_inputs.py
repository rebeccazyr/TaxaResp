#!/usr/bin/env python3
"""Replace task-specific role text with each taxonomy node's original label."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument(
        "--root-label",
        default="",
        help=(
            "Optional explicit text for __root__. By default its original "
            "node_name (for example, 'Whole paper') is used like every other node."
        ),
    )
    parser.add_argument("--manifest", default="")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def concept_label_row(row: dict, root_label: str = "") -> dict:
    result = dict(row)
    label = str(result.get("node_name") or "").strip()
    if str(result.get("node_id") or "") == "__root__" and root_label:
        label = root_label.strip()
    if not label:
        raise ValueError(
            f"missing node_name for role id={result.get('id')!r}"
        )
    result["role_description"] = label
    result["role_text_source"] = "taxonomy_concept_label"
    return result


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    role_ids: set[str] = set()
    paper_ids: set[str] = set()
    unique_labels: set[str] = set()
    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "w",
        encoding="utf-8",
    ) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = concept_label_row(json.loads(line), args.root_label)
            role_id = str(row.get("id") or "")
            if not role_id:
                raise ValueError(f"missing id at line {line_number}")
            if role_id in role_ids:
                raise ValueError(f"duplicate id at line {line_number}: {role_id}")
            role_ids.add(role_id)
            paper_ids.add(str(row.get("paper_id") or ""))
            unique_labels.add(str(row["role_description"]))
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else output_path.with_name("concept_label_manifest.json")
    )
    manifest = {
        "method": "concept_labels",
        "input_jsonl": str(input_path),
        "input_sha256": sha256(input_path),
        "output_jsonl": str(output_path),
        "output_sha256": sha256(output_path),
        "rows": count,
        "papers": len(paper_ids),
        "unique_labels": len(unique_labels),
        "root_label_override": args.root_label,
        "invariant": (
            "all fields and row order are preserved except role_description; "
            "role_text_source is added"
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
