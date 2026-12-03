#!/usr/bin/env python3
"""Add PatentsView abstracts to the canonical USPTO task/history JSONL files.

The base temporal dataset is preserved.  The default output is a self-contained
copy under ``outputs/uspto_role_temporal_splits_with_abstracts``: five canonical
JSONL files are rewritten with abstracts, while unchanged TSV, manifest, and
collaboration artifacts are copied from the source dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
KDD_ROOT = SCRIPT_DIR.parent
if str(KDD_ROOT) not in sys.path:
    sys.path.insert(0, str(KDD_ROOT))

from src.uspto_abstracts import (  # noqa: E402
    collect_requested_patent_ids,
    enrich_jsonl,
    scan_selected_abstracts,
)


JSONL_SPECS = {
    Path("train_5000.jsonl"): {"update_text": False, "history_cutoff_year": None},
    Path("test_2018_500.jsonl"): {
        "update_text": False,
        "history_cutoff_year": None,
    },
    Path("test_2019_500_hist_ge5.jsonl"): {
        "update_text": False,
        "history_cutoff_year": None,
    },
    Path("history_pre_2018/history_patent_texts.jsonl"): {
        "update_text": True,
        "history_cutoff_year": 2018,
    },
    Path("history_pre_2019/history_patent_texts.jsonl"): {
        "update_text": True,
        "history_cutoff_year": 2019,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--abstract-tsv",
        default="data/raw/uspto_patentsview_2024/g_patent_abstract.tsv",
    )
    parser.add_argument(
        "--source-dir", default="outputs/uspto_role_temporal_splits"
    )
    parser.add_argument(
        "--out-dir", default="outputs/uspto_role_temporal_splits_with_abstracts"
    )
    parser.add_argument("--progress-every", type=int, default=1_000_000)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace known generated files if the output directory already exists.",
    )
    parser.add_argument(
        "--skip-support-files",
        action="store_true",
        help="Write only enriched JSONL and reports instead of a self-contained copy.",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (KDD_ROOT / value).resolve()


def source_signature(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def copy_support_files(source_dir: Path, output_dir: Path) -> int:
    enriched_paths = set(JSONL_SPECS)
    copied = 0
    for source_path in source_dir.rglob("*"):
        if not source_path.is_file():
            continue
        relative = source_path.relative_to(source_dir)
        if relative in enriched_paths:
            continue
        output_path = output_dir / relative
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, output_path)
        copied += 1
    return copied


def update_manifest(
    source_dir: Path,
    output_dir: Path,
    abstract_path: Path,
    report: dict,
) -> None:
    source_manifest = source_dir / "manifest.json"
    manifest = (
        json.loads(source_manifest.read_text(encoding="utf-8"))
        if source_manifest.exists()
        else {}
    )
    manifest["abstract_enrichment"] = {
        "source_dataset_dir": str(source_dir),
        "abstract_source": source_signature(abstract_path),
        "requested_unique_patent_ids": report["scan"][
            "requested_unique_patent_ids"
        ],
        "nonempty_abstracts": report["scan"]["nonempty_abstracts"],
        "missing_abstracts": report["scan"]["missing_from_abstract_table"]
        + report["scan"]["empty_abstracts"],
        "history_text_format": "title\\nabstract; title only when abstract is missing",
    }
    write_json(output_dir / "manifest.json", manifest)


def main() -> None:
    args = parse_args()
    abstract_path = resolve(args.abstract_tsv)
    source_dir = resolve(args.source_dir)
    output_dir = resolve(args.out_dir)
    if not abstract_path.is_file():
        raise FileNotFoundError(abstract_path)
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    if source_dir == output_dir:
        raise ValueError("--out-dir must differ from --source-dir")
    existing_output = output_dir.exists() and any(output_dir.iterdir())
    if existing_output and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} is not empty; pass --overwrite to replace known files"
        )

    source_paths = [source_dir / relative for relative in JSONL_SPECS]
    missing_sources = [path for path in source_paths if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(f"missing canonical JSONL files: {missing_sources}")

    requested, input_stats = collect_requested_patent_ids(source_paths)
    print(f"requested_unique_patent_ids={len(requested):,}", flush=True)

    started = time.monotonic()

    def show_progress(rows: int, matched: int) -> None:
        elapsed = time.monotonic() - started
        print(
            f"abstract_scan rows={rows:,} matched={matched:,} elapsed={elapsed:.1f}s",
            flush=True,
        )

    abstracts, scan_stats = scan_selected_abstracts(
        abstract_path,
        requested,
        progress_every=args.progress_every,
        progress_callback=show_progress,
    )
    missing_ids = sorted(requested - abstracts.keys())
    empty_abstract_ids = sorted(
        patent_id for patent_id, abstract in abstracts.items() if not abstract
    )
    scan_stats["elapsed_seconds"] = round(time.monotonic() - started, 3)
    print(
        "abstract_scan_complete "
        f"matched={scan_stats['matched_unique_patent_ids']:,} "
        f"nonempty={scan_stats['nonempty_abstracts']:,} "
        f"missing={scan_stats['missing_from_abstract_table']:,}",
        flush=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_stats: dict[str, dict] = {}
    for relative, options in JSONL_SPECS.items():
        stats = enrich_jsonl(
            source_dir / relative,
            output_dir / relative,
            abstracts,
            update_text=bool(options["update_text"]),
            history_cutoff_year=options["history_cutoff_year"],
        )
        output_stats[str(relative)] = stats
        print(
            f"wrote={relative} records={stats['records']:,} "
            f"coverage={100 * float(stats['abstract_coverage']):.3f}%",
            flush=True,
        )

    copied_support_files = 0
    if not args.skip_support_files:
        copied_support_files = copy_support_files(source_dir, output_dir)
        print(f"copied_support_files={copied_support_files}", flush=True)

    report = {
        "schema_version": 1,
        "source_dataset_dir": str(source_dir),
        "output_dataset_dir": str(output_dir),
        "abstract_source": source_signature(abstract_path),
        "input_files": input_stats,
        "scan": scan_stats,
        "missing_patent_id_examples": missing_ids[:100],
        "empty_abstract_patent_id_examples": empty_abstract_ids[:100],
        "output_files": output_stats,
        "copied_support_files": copied_support_files,
    }
    write_json(output_dir / "abstract_coverage_report.json", report)
    update_manifest(source_dir, output_dir, abstract_path, report)
    print(f"report={output_dir / 'abstract_coverage_report.json'}", flush=True)
    print(f"output_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
