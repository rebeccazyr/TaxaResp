"""Utilities for building one deduplicated USPTO history embedding table."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield row


def _record_id(row: dict) -> str:
    return str(row.get("id") or row.get("patent_id") or "").strip()


def _normalized_text(row: dict) -> str:
    return " ".join(str(row.get("text") or "").split())


def _text_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def merge_history_texts(
    input_paths: Sequence[Path],
    output_path: Path,
) -> dict:
    """Write first-seen unique patent texts and validate duplicate text equality."""
    if not input_paths:
        raise ValueError("At least one input JSONL is required")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_digests: dict[str, bytes] = {}
    source_stats: list[dict] = []
    duplicates = 0
    total_chars = 0

    with output_path.open("w", encoding="utf-8") as out:
        for input_path in input_paths:
            source_rows = 0
            source_unique_rows = 0
            source_duplicates = 0
            for row in _iter_jsonl(input_path):
                source_rows += 1
                patent_id = _record_id(row)
                text = _normalized_text(row)
                if not patent_id:
                    raise ValueError(f"Missing patent id in {input_path}")
                if not text:
                    raise ValueError(f"Missing text for patent {patent_id} in {input_path}")

                digest = _text_digest(text)
                previous_digest = seen_digests.get(patent_id)
                if previous_digest is not None:
                    duplicates += 1
                    source_duplicates += 1
                    if previous_digest != digest:
                        raise ValueError(
                            f"Conflicting text for duplicate patent id {patent_id}"
                        )
                    continue

                seen_digests[patent_id] = digest
                source_unique_rows += 1
                total_chars += len(text)
                out.write(
                    json.dumps(
                        {"id": patent_id, "paper_id": patent_id, "text": text},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                out.write("\n")

            source_stats.append(
                {
                    "path": str(input_path),
                    "rows": source_rows,
                    "new_unique_rows": source_unique_rows,
                    "duplicate_rows": source_duplicates,
                }
            )

    return {
        "input_sources": source_stats,
        "unique_records": len(seen_digests),
        "duplicate_records": duplicates,
        "text_conflicts": 0,
        "total_normalized_text_chars": total_chars,
        "output_jsonl": str(output_path),
    }


def _load_ids_tsv(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or "id" not in reader.fieldnames:
            raise ValueError(f"Expected an id column in {path}")
        ids = [str(row["id"]).strip() for row in reader]
    if not ids or any(not item for item in ids):
        raise ValueError(f"Empty or missing ids in {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {path}")
    return ids


def _nonzero_row_mask(arr: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    mask = np.zeros(arr.shape[0], dtype=bool)
    for start in range(0, arr.shape[0], chunk_size):
        end = min(start + chunk_size, arr.shape[0])
        mask[start:end] = np.any(arr[start:end] != 0.0, axis=1)
    return mask


def seed_embedding_matrix(
    union_jsonl: Path,
    output_npy: Path,
    seed_ids_tsv: Path,
    seed_embeddings_npy: Path,
) -> dict:
    """Create a zero-filled union matrix and copy completed seed rows by id."""
    seed_ids = _load_ids_tsv(seed_ids_tsv)
    seed_arr = np.load(seed_embeddings_npy, mmap_mode="r")
    if seed_arr.ndim != 2:
        raise ValueError(f"Expected 2D seed embeddings, got {seed_arr.shape}")
    if seed_arr.shape[0] != len(seed_ids):
        raise ValueError(
            f"Seed row mismatch: ids={len(seed_ids)} embeddings={seed_arr.shape[0]}"
        )

    seed_mask = _nonzero_row_mask(seed_arr)
    completed_seed_rows = np.flatnonzero(seed_mask)
    seed_index_by_id = {seed_ids[int(idx)]: int(idx) for idx in completed_seed_rows}

    union_ids = [_record_id(row) for row in _iter_jsonl(union_jsonl)]
    if any(not item for item in union_ids):
        raise ValueError(f"Missing ids in {union_jsonl}")
    if len(union_ids) != len(set(union_ids)):
        raise ValueError(f"Duplicate ids in {union_jsonl}")

    output_npy.parent.mkdir(parents=True, exist_ok=True)
    output_arr = np.lib.format.open_memmap(
        output_npy,
        mode="w+",
        dtype=np.float32,
        shape=(len(union_ids), seed_arr.shape[1]),
    )
    copied = 0
    for output_idx, patent_id in enumerate(union_ids):
        seed_idx = seed_index_by_id.get(patent_id)
        if seed_idx is None:
            continue
        output_arr[output_idx] = seed_arr[seed_idx]
        copied += 1
    output_arr.flush()

    return {
        "output_npy": str(output_npy),
        "shape": [len(union_ids), int(seed_arr.shape[1])],
        "dtype": "float32",
        "available_nonzero_seed_rows": int(seed_mask.sum()),
        "copied_seed_rows": copied,
        "unmatched_nonzero_seed_rows": int(seed_mask.sum()) - copied,
        "remaining_zero_rows": len(union_ids) - copied,
        "seed_ids_tsv": str(seed_ids_tsv),
        "seed_embeddings_npy": str(seed_embeddings_npy),
    }

