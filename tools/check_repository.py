#!/usr/bin/env python3
"""Check GitHub upload limits, local paths, credentials, and required files."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
HARD_FILE_LIMIT = 100 * 1024 * 1024
BROWSER_FILE_LIMIT = 25 * 1024 * 1024
TEXT_SUFFIXES = {
    ".cff", ".csv", ".html", ".js", ".json", ".jsonl", ".md", ".mjs",
    ".py", ".rst", ".sh", ".tex", ".toml", ".tsv", ".txt", ".yaml", ".yml",
}
FORBIDDEN_PATHS = (
    "/Users" + "/" + "yiruizhang",
    "/home" + "/" + "yirui",
    "/opt" + "/" + "anaconda3",
)
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?:OPENAI|TOGETHER)_API_KEY\s*=\s*[A-Za-z0-9_-]{12,}"),
)
REQUIRED = (
    "README.md",
    "CITATION.cff",
    "requirements.txt",
    "src/stage2_cut_training.py",
    "scripts/train_stage1.py",
    "scripts/train_stage2_cut_classifier.py",
    "data/dblp/train_2018_3000.jsonl",
    "data/dblp/valid_2018_500.jsonl",
    "data/dblp/test_2019_500.jsonl",
    "data/uspto/train_2018_3000.jsonl",
    "data/uspto/valid_2018_500.jsonl",
    "data/uspto/test_2019_500.jsonl",
    "models/dblp/stage1/checkpoint_epoch_0005.pt",
    "models/dblp/stage2/best_model.pt",
    "models/uspto/stage1/checkpoint_epoch_0009.pt",
    "paper/taxaresp.pdf",
)


def iter_files():
    for current, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".pytest_cache"})
        for name in sorted(files):
            yield Path(current) / name


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-checksums", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    files = list(iter_files())
    total_bytes = 0
    checksum_rows: list[tuple[str, str]] = []

    for required in REQUIRED:
        if not (ROOT / required).exists():
            errors.append(f"missing required file: {required}")

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        total_bytes += size
        if size >= HARD_FILE_LIMIT:
            errors.append(f"file exceeds GitHub 100MiB limit: {rel} ({size} bytes)")
        elif size >= BROWSER_FILE_LIMIT:
            warnings.append(f"file exceeds browser-upload 25MiB limit: {rel} ({size} bytes)")
        if path.suffix.lower() in TEXT_SUFFIXES and size <= 25 * 1024 * 1024:
            text = path.read_text(encoding="utf-8", errors="replace")
            for prefix in FORBIDDEN_PATHS:
                if prefix in text:
                    errors.append(f"local absolute path {prefix!r} in {rel}")
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    errors.append(f"possible credential in {rel}")
        if rel not in {"CHECKSUMS.sha256"}:
            checksum_rows.append((sha256(path), rel))

    if not (ROOT / "models/uspto/stage2/best_model.pt").exists():
        warnings.append("USPTO Stage-2 checkpoint is absent; restore or retrain it for fresh inference")

    if args.write_checksums:
        checksum_path = ROOT / "CHECKSUMS.sha256"
        checksum_path.write_text(
            "".join(f"{digest}  {rel}\n" for digest, rel in sorted(checksum_rows, key=lambda row: row[1])),
            encoding="utf-8",
        )

    print(f"files: {len(files)}")
    print(f"size_bytes: {total_bytes}")
    print(f"errors: {len(errors)}")
    print(f"warnings: {len(warnings)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

