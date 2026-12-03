#!/usr/bin/env python3
"""Assemble per-role concept-label embeddings from reusable text caches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role-jsonl",
        action="append",
        required=True,
        help="Concept-label role JSONL to scan; repeat for multiple splits.",
    )
    parser.add_argument("--cache-text-jsonl", required=True)
    parser.add_argument("--cache-ids-tsv", required=True)
    parser.add_argument("--cache-embeddings", required=True)
    parser.add_argument("--supplemental-text-jsonl", default="")
    parser.add_argument("--supplemental-ids-tsv", default="")
    parser.add_argument("--supplemental-embeddings", default="")
    parser.add_argument("--missing-jsonl", default="")
    parser.add_argument(
        "--write-split",
        action="append",
        default=[],
        metavar="ROLE_JSONL,IDS_TSV,EMBEDDINGS_NPY,METRICS_JSON",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            str(row["id"])
            for row in csv.DictReader(handle, delimiter="\t")
        ]


def load_text_embedding_table(
    text_jsonl: Path,
    ids_tsv: Path,
    embeddings_npy: Path,
) -> dict[str, np.ndarray]:
    text_by_id = {
        str(row["id"]): str(row.get("text") or row.get("role_description") or "")
        for row in iter_jsonl(text_jsonl)
    }
    ids = read_ids(ids_tsv)
    embeddings = np.load(embeddings_npy, mmap_mode="r")
    if len(ids) != len(embeddings):
        raise ValueError(f"row mismatch: {ids_tsv} vs {embeddings_npy}")
    result: dict[str, np.ndarray] = {}
    for row_idx, record_id in enumerate(ids):
        text = text_by_id.get(record_id, "")
        if not text:
            raise ValueError(f"missing text for cached id={record_id}")
        vector = np.asarray(embeddings[row_idx], dtype=np.float32)
        existing = result.get(text)
        if existing is not None:
            denominator = max(
                float(np.linalg.norm(existing) * np.linalg.norm(vector)),
                1e-12,
            )
            cosine = float(existing @ vector) / denominator
            if cosine < 0.999:
                raise ValueError(
                    f"conflicting cached embeddings for text={text!r}: "
                    f"cosine={cosine}"
                )
            continue
        result[text] = vector
    return result


def request_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_missing(path: Path, labels: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for label in sorted(labels):
            handle.write(
                json.dumps(
                    {"id": request_id(label), "text": label},
                    ensure_ascii=False,
                )
                + "\n"
            )


def parse_split_spec(spec: str) -> tuple[Path, Path, Path, Path]:
    fields = [Path(item) for item in spec.split(",")]
    if len(fields) != 4:
        raise ValueError(
            "--write-split requires ROLE_JSONL,IDS_TSV,EMBEDDINGS_NPY,METRICS_JSON"
        )
    return fields[0], fields[1], fields[2], fields[3]


def write_split(
    role_jsonl: Path,
    ids_tsv: Path,
    embeddings_npy: Path,
    metrics_json: Path,
    by_text: dict[str, np.ndarray],
) -> None:
    rows = list(iter_jsonl(role_jsonl))
    if not rows:
        raise ValueError(f"no role rows: {role_jsonl}")
    missing = sorted(
        {
            str(row.get("role_description") or "")
            for row in rows
            if str(row.get("role_description") or "") not in by_text
        }
    )
    if missing:
        raise ValueError(
            f"{role_jsonl} has {len(missing)} labels without embeddings"
        )
    matrix = np.vstack(
        [by_text[str(row["role_description"])] for row in rows]
    ).astype(np.float32, copy=False)
    ids_tsv.parent.mkdir(parents=True, exist_ok=True)
    with ids_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "text_chars", "source_jsonl"],
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            text = str(row["role_description"])
            writer.writerow(
                {
                    "id": str(row["id"]),
                    "text_chars": len(text),
                    "source_jsonl": str(role_jsonl),
                }
            )
    np.save(embeddings_npy, matrix)
    norms = np.linalg.norm(matrix, axis=1)
    metrics = {
        "method": "reuse_exact_text_embedding_cache",
        "role_jsonl": str(role_jsonl),
        "ids_out": str(ids_tsv),
        "embeddings_out": str(embeddings_npy),
        "records": len(rows),
        "unique_labels": len({str(row["role_description"]) for row in rows}),
        "dim": int(matrix.shape[1]),
        "dtype": str(matrix.dtype),
        "zero_rows": int((norms <= 1e-12).sum()),
        "nonfinite_rows": int((~np.isfinite(matrix).all(axis=1)).sum()),
        "max_unit_norm_error": float(np.max(np.abs(norms - 1.0))),
    }
    metrics_json.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    by_text = load_text_embedding_table(
        Path(args.cache_text_jsonl),
        Path(args.cache_ids_tsv),
        Path(args.cache_embeddings),
    )
    if any(
        (
            args.supplemental_text_jsonl,
            args.supplemental_ids_tsv,
            args.supplemental_embeddings,
        )
    ):
        if not all(
            (
                args.supplemental_text_jsonl,
                args.supplemental_ids_tsv,
                args.supplemental_embeddings,
            )
        ):
            raise ValueError("all three supplemental paths are required together")
        by_text.update(
            load_text_embedding_table(
                Path(args.supplemental_text_jsonl),
                Path(args.supplemental_ids_tsv),
                Path(args.supplemental_embeddings),
            )
        )

    needed_labels = {
        str(row.get("role_description") or "")
        for role_path in args.role_jsonl
        for row in iter_jsonl(Path(role_path))
    }
    missing = needed_labels - set(by_text)
    if args.missing_jsonl:
        write_missing(Path(args.missing_jsonl), missing)
    print(
        json.dumps(
            {
                "needed_labels": len(needed_labels),
                "cached_labels": len(needed_labels) - len(missing),
                "missing_labels": len(missing),
                "missing_jsonl": args.missing_jsonl,
            },
            ensure_ascii=False,
        )
    )
    if missing and args.write_split:
        raise SystemExit(
            f"cannot write split embeddings until {len(missing)} labels are embedded"
        )
    for spec in args.write_split:
        write_split(*parse_split_spec(spec), by_text)


if __name__ == "__main__":
    main()
