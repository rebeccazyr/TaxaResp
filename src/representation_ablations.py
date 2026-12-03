"""Utilities for representation-only ablations that preserve task structure."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


ROLE_JSONL = "stage1_task_node_role_descriptions.jsonl"
ROLE_IDS_TSV = "role_description_embedding_ids.tsv"
ROLE_EMBEDDINGS_NPY = "role_description_embeddings.npy"
SPLIT_MANIFEST = "shared_whole_task_role_manifest.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def read_first_tsv_column(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty ID table: {path}") from exc
        return [str(row[0]) for row in reader if row]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def structure_signature(rows: Iterable[Mapping[str, Any]]) -> str:
    """Hash every role-record field except the text representation itself."""

    digest = hashlib.sha256()
    for row in rows:
        structural_row = {
            key: value
            for key, value in row.items()
            if key not in {"role_description", "evidence_spans"}
        }
        digest.update(
            json.dumps(
                structural_row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def root_row_indices(
    rows: Sequence[Mapping[str, Any]],
    embedding_ids: Sequence[str],
) -> tuple[np.ndarray, dict[str, int]]:
    if len(rows) != len(embedding_ids):
        raise ValueError(
            f"role rows ({len(rows)}) and embedding IDs "
            f"({len(embedding_ids)}) differ"
        )
    row_ids = [str(row["id"]) for row in rows]
    if row_ids != list(embedding_ids):
        mismatch = next(
            (
                index
                for index, (row_id, embedding_id) in enumerate(
                    zip(row_ids, embedding_ids)
                )
                if row_id != embedding_id
            ),
            min(len(row_ids), len(embedding_ids)),
        )
        raise ValueError(f"role/embedding ID order mismatch at row {mismatch}")

    root_by_paper: dict[str, int] = {}
    paper_ids: list[str] = []
    for index, row in enumerate(rows):
        paper_id = str(row["paper_id"])
        paper_ids.append(paper_id)
        is_root = bool(row.get("is_root")) or str(row.get("node_id")) == "__root__"
        if not is_root:
            continue
        if paper_id in root_by_paper:
            raise ValueError(f"multiple whole-task roots for paper {paper_id}")
        root_by_paper[paper_id] = index

    missing_roots = sorted(set(paper_ids) - set(root_by_paper))
    if missing_roots:
        raise ValueError(
            f"missing whole-task roots for {len(missing_roots)} papers; "
            f"first={missing_roots[0]}"
        )
    return (
        np.asarray([root_by_paper[paper_id] for paper_id in paper_ids], dtype=np.int64),
        root_by_paper,
    )


def build_shared_whole_task_role_split(
    source_dir: Path,
    out_dir: Path,
    *,
    chunk_size: int = 8192,
) -> dict[str, Any]:
    """Replace every task-node vector with its task's root vector.

    The role JSONL and embedding-ID table are copied byte-for-byte. Therefore
    node IDs, names, weights, parent links, and row order stay identical to the
    full representation; only the NPY values change.
    """

    source_dir = Path(source_dir)
    out_dir = Path(out_dir)
    source_jsonl = source_dir / ROLE_JSONL
    source_ids = source_dir / ROLE_IDS_TSV
    source_embeddings_path = source_dir / ROLE_EMBEDDINGS_NPY
    for path in (source_jsonl, source_ids, source_embeddings_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(source_jsonl)
    embedding_ids = read_first_tsv_column(source_ids)
    row_to_root, root_by_paper = root_row_indices(rows, embedding_ids)
    source_embeddings = np.load(source_embeddings_path, mmap_mode="r")
    if source_embeddings.ndim != 2:
        raise ValueError(
            f"expected a 2D role matrix, got shape {source_embeddings.shape}"
        )
    if int(source_embeddings.shape[0]) != len(rows):
        raise ValueError(
            f"role matrix rows ({source_embeddings.shape[0]}) and role records "
            f"({len(rows)}) differ"
        )
    if not np.isfinite(source_embeddings).all():
        raise ValueError(f"source role matrix contains non-finite values: {source_dir}")
    root_matrix = np.asarray(
        source_embeddings[np.asarray(list(root_by_paper.values()), dtype=np.int64)]
    )
    if np.any(np.linalg.norm(root_matrix, axis=1) <= 1e-12):
        raise ValueError(f"source role matrix contains a zero root vector: {source_dir}")

    out_jsonl = out_dir / ROLE_JSONL
    out_ids = out_dir / ROLE_IDS_TSV
    out_embeddings_path = out_dir / ROLE_EMBEDDINGS_NPY
    temporary_embeddings_path = out_dir / f".{ROLE_EMBEDDINGS_NPY}.tmp"
    try:
        shutil.copy2(source_jsonl, out_jsonl)
        shutil.copy2(source_ids, out_ids)
        output = np.lib.format.open_memmap(
            temporary_embeddings_path,
            mode="w+",
            dtype=source_embeddings.dtype,
            shape=source_embeddings.shape,
        )
        for start in range(0, len(rows), chunk_size):
            stop = min(start + chunk_size, len(rows))
            output[start:stop] = source_embeddings[row_to_root[start:stop]]
        output.flush()
        del output
        os.replace(temporary_embeddings_path, out_embeddings_path)
    except BaseException:
        temporary_embeddings_path.unlink(missing_ok=True)
        raise

    output_embeddings = np.load(out_embeddings_path, mmap_mode="r")
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        expected = source_embeddings[row_to_root[start:stop]]
        if not np.array_equal(output_embeddings[start:stop], expected):
            raise RuntimeError(f"shared-role verification failed at rows {start}:{stop}")

    source_structure = structure_signature(rows)
    output_rows = read_jsonl(out_jsonl)
    output_structure = structure_signature(output_rows)
    if source_structure != output_structure:
        raise RuntimeError("task structure changed while building shared-role inputs")

    manifest = {
        "representation_ablation": "shared_whole_task_role",
        "definition": (
            "For every task, every root and non-root role embedding row is an "
            "exact copy of that task's __root__/Whole paper embedding."
        ),
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "rows": len(rows),
        "tasks": len(root_by_paper),
        "root_rows": len(root_by_paper),
        "nonroot_rows": len(rows) - len(root_by_paper),
        "embedding_shape": list(source_embeddings.shape),
        "embedding_dtype": str(source_embeddings.dtype),
        "role_jsonl_byte_identical": sha256_file(source_jsonl)
        == sha256_file(out_jsonl),
        "role_ids_byte_identical": sha256_file(source_ids) == sha256_file(out_ids),
        "source_structure_sha256": source_structure,
        "output_structure_sha256": output_structure,
        "source_embeddings_sha256": sha256_file(source_embeddings_path),
        "output_embeddings_sha256": sha256_file(out_embeddings_path),
        "all_rows_equal_task_root": True,
        "preserved_fields": (
            "all JSONL fields including node IDs, node names, node weights, "
            "direct/root flags, and tree parent links"
        ),
    }
    (out_dir / SPLIT_MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest

