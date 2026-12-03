#!/usr/bin/env python3
"""Prepare a cache-seeded embedding table for the two 10K DBLP pools.

The output table is the de-duplicated union of both history JSONL files. Rows
already present in the established DBLP OpenAI embedding tables are copied into
the output matrix. Missing rows remain all-zero so the existing parallel
embedding script can fill only those rows with ``--resume``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRE_INPUT = (
    REPO_ROOT
    / "outputs/candidate_pool_experiment/pre2019_sampled_10k/"
    "pre19_expert_history_inputs/history_paper_texts.jsonl"
)
DEFAULT_GT_INPUT = (
    REPO_ROOT
    / "outputs/candidate_pool_experiment/gt_covered_matched_10k/"
    "gt_cover_expert_history_inputs/history_paper_texts.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "outputs/candidate_pool_experiment/history_embeddings_openai_union"
)
DEFAULT_KDD_ROOT = Path(
    os.environ.get(
        "OPENTF_KDD_ROOT",
        str(REPO_ROOT),
    )
)
DEFAULT_CACHE_DIRS = (
    DEFAULT_KDD_ROOT
    / "outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/"
    "train_history_paper_embeddings_inputs",
    DEFAULT_KDD_ROOT
    / "outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2/"
    "test_history_paper_embeddings_inputs",
    DEFAULT_KDD_ROOT
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/"
    "test_history_embeddings_openai",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-input", type=Path, default=DEFAULT_PRE_INPUT)
    parser.add_argument("--gt-input", type=Path, default=DEFAULT_GT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cache-dir",
        action="append",
        type=Path,
        dest="cache_dirs",
        help="Existing embedding directory; may be repeated. Defaults to train/dev/test DBLP caches.",
    )
    parser.add_argument("--model", default="text-embedding-3-small")
    parser.add_argument("--dimensions", type=int, default=1536)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Replace this script's known output files and rebuild from source inputs.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing output table without changing it.",
    )
    parser.add_argument("--validation-chunk-size", type=int, default=4096)
    args = parser.parse_args()
    if not args.cache_dirs:
        args.cache_dirs = list(DEFAULT_CACHE_DIRS)
    return args


def normalize_text(value: object) -> str:
    return " ".join(str(value or "").split())


def iter_jsonl(path: Path) -> Iterable[tuple[bytes, dict]]:
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"expected object at {path}:{line_number}")
            yield raw, obj


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def known_output_paths(output_dir: Path) -> list[Path]:
    return [
        output_dir / "history_paper_texts.jsonl",
        output_dir / "history_paper_embedding_ids.tsv",
        output_dir / "history_paper_embeddings.npy",
        output_dir / "pool_memberships.tsv",
        output_dir / "history_paper_embedding_manifest.json",
        output_dir / "history_paper_embedding_validation.json",
        output_dir / "history_paper_embedding_metrics.json",
    ]


def remove_known_outputs(output_dir: Path) -> None:
    for path in known_output_paths(output_dir):
        if path.exists() or path.is_symlink():
            path.unlink()
    for path in output_dir.glob("*.building"):
        path.unlink()


def load_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"missing id column: {path}")
        result = [str(row["id"]).strip() for row in reader]
    if not result or any(not value for value in result):
        raise ValueError(f"empty or invalid ID table: {path}")
    return result


def copy_cache_rows(
    cache_dir: Path,
    id_to_row: dict[str, int],
    output: np.memmap,
    filled: np.ndarray,
    dimensions: int,
    chunk_size: int = 4096,
) -> dict:
    ids_path = cache_dir / "history_paper_embedding_ids.tsv"
    embeddings_path = cache_dir / "history_paper_embeddings.npy"
    if not ids_path.is_file() or not embeddings_path.is_file():
        raise FileNotFoundError(
            f"cache requires history_paper_embedding_ids.tsv and history_paper_embeddings.npy: {cache_dir}"
        )

    source_ids = load_ids(ids_path)
    source = np.load(embeddings_path, mmap_mode="r")
    if source.ndim != 2 or source.shape != (len(source_ids), dimensions):
        raise ValueError(
            f"cache shape mismatch for {cache_dir}: ids={len(source_ids)} npy={source.shape}"
        )

    source_rows: list[int] = []
    target_rows: list[int] = []
    candidate_hits = 0
    duplicate_hits = 0
    copied = 0

    def flush() -> None:
        nonlocal copied
        if not source_rows:
            return
        vectors = np.asarray(source[source_rows], dtype=np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError(f"non-finite vectors found in cache {cache_dir}")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= 0.0):
            raise ValueError(f"zero vectors found in cache {cache_dir}")
        output[target_rows] = vectors
        filled[target_rows] = True
        copied += len(target_rows)
        source_rows.clear()
        target_rows.clear()

    for source_row, paper_id in enumerate(source_ids):
        target_row = id_to_row.get(paper_id)
        if target_row is None:
            continue
        candidate_hits += 1
        if filled[target_row]:
            duplicate_hits += 1
            continue
        source_rows.append(source_row)
        target_rows.append(target_row)
        if len(source_rows) >= chunk_size:
            flush()
    flush()
    return {
        "cache_dir": str(cache_dir),
        "source_rows": len(source_ids),
        "candidate_hits": candidate_hits,
        "duplicate_hits": duplicate_hits,
        "new_rows_copied": copied,
    }


def prepare(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "history_paper_embedding_manifest.json"
    expected_paths = known_output_paths(output_dir)[:5]

    if args.rebuild:
        remove_known_outputs(output_dir)
    elif manifest_path.exists():
        missing = [str(path) for path in expected_paths if not path.exists()]
        if missing:
            raise SystemExit(
                "existing manifest is incomplete; rerun with --rebuild. Missing: "
                + ", ".join(missing)
            )
        print(f"prepared_output_exists={output_dir}")
        print("Use --validate-only to inspect it or --rebuild to replace it.")
        return
    elif any(path.exists() for path in expected_paths):
        raise SystemExit(
            f"partial preparation found in {output_dir}; inspect it or rerun with --rebuild"
        )

    try:
        import tiktoken
    except ImportError as exc:
        raise SystemExit("Missing tiktoken; install it in the selected Python environment") from exc
    encoding = tiktoken.encoding_for_model(args.model)

    pools = (
        ("pre2019_sampled_10k", args.pre_input.resolve(), 1),
        ("gt_covered_matched_10k", args.gt_input.resolve(), 2),
    )
    for _, path, _ in pools:
        if not path.is_file():
            raise FileNotFoundError(path)

    union_jsonl = output_dir / "history_paper_texts.jsonl"
    ids_tsv = output_dir / "history_paper_embedding_ids.tsv"
    memberships_tsv = output_dir / "pool_memberships.tsv"
    embeddings_npy = output_dir / "history_paper_embeddings.npy"
    union_tmp = union_jsonl.with_suffix(union_jsonl.suffix + ".building")
    ids_tmp = ids_tsv.with_suffix(ids_tsv.suffix + ".building")
    memberships_tmp = memberships_tsv.with_suffix(memberships_tsv.suffix + ".building")
    embeddings_tmp = embeddings_npy.with_suffix(embeddings_npy.suffix + ".building")

    id_to_seen: dict[str, tuple[int, bytes]] = {}
    row_ids: list[str] = []
    token_counts: list[int] = []
    memberships: list[int] = []
    pool_records: dict[str, int] = {}
    pool_unique_ids: dict[str, int] = {}
    duplicate_rows = 0

    try:
        with union_tmp.open("wb") as union_handle, ids_tmp.open(
            "w", encoding="utf-8", newline=""
        ) as ids_handle:
            ids_writer = csv.writer(ids_handle, delimiter="\t")
            ids_writer.writerow(
                ["id", "text_chars", "input_tokens", "source_pool", "source_jsonl"]
            )
            for label, source_path, bit in pools:
                records = 0
                unique_in_pool: set[str] = set()
                for raw, obj in iter_jsonl(source_path):
                    records += 1
                    paper_id = str(obj.get("id") or obj.get("paper_id") or "").strip()
                    text = normalize_text(obj.get("text"))
                    if not paper_id or not text:
                        raise ValueError(
                            f"record missing id/text in {source_path} near record {records}"
                        )
                    if paper_id in unique_in_pool:
                        raise ValueError(f"duplicate paper ID inside {label}: {paper_id}")
                    unique_in_pool.add(paper_id)
                    text_digest = hashlib.sha256(text.encode("utf-8")).digest()
                    previous = id_to_seen.get(paper_id)
                    if previous is not None:
                        row, previous_digest = previous
                        if previous_digest != text_digest:
                            raise ValueError(
                                f"conflicting text for paper ID {paper_id} across candidate pools"
                            )
                        memberships[row] |= bit
                        duplicate_rows += 1
                        continue

                    row = len(row_ids)
                    input_tokens = len(encoding.encode(text))
                    if input_tokens > 8192:
                        raise ValueError(
                            f"paper {paper_id} has {input_tokens} tokens, exceeding embedding limit"
                        )
                    id_to_seen[paper_id] = (row, text_digest)
                    row_ids.append(paper_id)
                    token_counts.append(input_tokens)
                    memberships.append(bit)
                    union_handle.write(raw.rstrip(b"\r\n") + b"\n")
                    ids_writer.writerow(
                        [paper_id, len(text), input_tokens, label, str(source_path)]
                    )
                pool_records[label] = records
                pool_unique_ids[label] = len(unique_in_pool)

        id_to_row = {paper_id: row for row, paper_id in enumerate(row_ids)}
        output = np.lib.format.open_memmap(
            embeddings_tmp,
            mode="w+",
            dtype=np.float32,
            shape=(len(row_ids), args.dimensions),
        )
        for start in range(0, len(row_ids), 4096):
            output[start : start + 4096] = 0.0
        filled = np.zeros(len(row_ids), dtype=bool)

        cache_reports = []
        for cache_dir in args.cache_dirs:
            report = copy_cache_rows(
                cache_dir.resolve(), id_to_row, output, filled, args.dimensions
            )
            cache_reports.append(report)
            print(
                f"cache={cache_dir} copied={report['new_rows_copied']:,} "
                f"duplicate_hits={report['duplicate_hits']:,}",
                flush=True,
            )
        output.flush()
        del output

        with memberships_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(
                ["id", "union_row", "in_pre2019_sampled_10k", "in_gt_covered_matched_10k"]
            )
            for row, (paper_id, mask) in enumerate(zip(row_ids, memberships)):
                writer.writerow([paper_id, row, int(bool(mask & 1)), int(bool(mask & 2))])

        cached_rows = int(filled.sum())
        missing_rows = len(row_ids) - cached_rows
        missing_tokens = int(
            sum(tokens for tokens, is_filled in zip(token_counts, filled) if not is_filled)
        )
        manifest = {
            "schema_version": 1,
            "status": "prepared_with_cached_rows",
            "model": args.model,
            "dimensions": args.dimensions,
            "normalized_embeddings": True,
            "pool_inputs": [
                {
                    "label": label,
                    "path": str(path),
                    "records": pool_records[label],
                    "unique_ids": pool_unique_ids[label],
                    "sha256": file_sha256(path),
                }
                for label, path, _ in pools
            ],
            "union_rows": len(row_ids),
            "cross_pool_duplicate_rows": duplicate_rows,
            "total_input_tokens": int(sum(token_counts)),
            "cached_rows": cached_rows,
            "missing_rows_to_embed": missing_rows,
            "missing_input_tokens": missing_tokens,
            "estimated_standard_api_cost_usd": missing_tokens * 0.02 / 1_000_000,
            "cache_reports": cache_reports,
            "files": {
                "texts_jsonl": str(union_jsonl),
                "ids_tsv": str(ids_tsv),
                "embeddings_npy": str(embeddings_npy),
                "pool_memberships_tsv": str(memberships_tsv),
            },
        }

        os.replace(union_tmp, union_jsonl)
        os.replace(ids_tmp, ids_tsv)
        os.replace(memberships_tmp, memberships_tsv)
        os.replace(embeddings_tmp, embeddings_npy)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"union_rows={len(row_ids):,}")
        print(f"cached_rows={cached_rows:,}")
        print(f"missing_rows_to_embed={missing_rows:,}")
        print(f"missing_input_tokens={missing_tokens:,}")
        print(f"estimated_standard_api_cost_usd={manifest['estimated_standard_api_cost_usd']:.6f}")
        print(f"output_dir={output_dir}")
    except Exception:
        for path in (union_tmp, ids_tmp, memberships_tmp, embeddings_tmp):
            if path.exists():
                path.unlink()
        raise


def validate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    ids_path = output_dir / "history_paper_embedding_ids.tsv"
    embeddings_path = output_dir / "history_paper_embeddings.npy"
    texts_path = output_dir / "history_paper_texts.jsonl"
    manifest_path = output_dir / "history_paper_embedding_manifest.json"
    for path in (ids_path, embeddings_path, texts_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    ids = load_ids(ids_path)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate IDs in union embedding ID table")
    text_rows = sum(1 for _ in iter_jsonl(texts_path))
    matrix = np.load(embeddings_path, mmap_mode="r")
    if matrix.shape != (len(ids), args.dimensions):
        raise ValueError(
            f"matrix shape mismatch: expected {(len(ids), args.dimensions)} got {matrix.shape}"
        )
    if text_rows != len(ids):
        raise ValueError(f"text/ID row mismatch: text={text_rows} ids={len(ids)}")

    zero_rows = 0
    nonfinite_rows = 0
    norm_min = float("inf")
    norm_max = 0.0
    for start in range(0, len(ids), args.validation_chunk_size):
        chunk = np.asarray(matrix[start : start + args.validation_chunk_size])
        finite = np.isfinite(chunk).all(axis=1)
        nonzero = np.any(chunk != 0.0, axis=1)
        nonfinite_rows += int((~finite).sum())
        zero_rows += int((~nonzero).sum())
        valid = finite & nonzero
        if valid.any():
            norms = np.linalg.norm(chunk[valid], axis=1)
            norm_min = min(norm_min, float(norms.min()))
            norm_max = max(norm_max, float(norms.max()))

    payload = {
        "rows": len(ids),
        "dimensions": args.dimensions,
        "zero_rows": zero_rows,
        "completed_rows": len(ids) - zero_rows,
        "nonfinite_rows": nonfinite_rows,
        "norm_min_nonzero": None if norm_min == float("inf") else norm_min,
        "norm_max_nonzero": None if norm_min == float("inf") else norm_max,
        "complete": zero_rows == 0 and nonfinite_rows == 0,
    }
    validation_path = output_dir / "history_paper_embedding_validation.json"
    validation_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if nonfinite_rows:
        raise SystemExit("validation failed: non-finite rows")


def main() -> None:
    args = parse_args()
    if args.validate_only:
        validate(args)
    else:
        prepare(args)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
