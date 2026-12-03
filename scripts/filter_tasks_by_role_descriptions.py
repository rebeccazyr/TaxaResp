#!/usr/bin/env python3
"""Filter a task JSONL to papers with completed role descriptions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-jsonl", required=True)
    parser.add_argument("--role-descriptions-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--manifest-out", default="")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def paper_id(row: dict) -> str:
    return str(row.get("paper_id") or row.get("patent_id") or row.get("id") or "")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    tasks_path = Path(args.tasks_jsonl)
    roles_path = Path(args.role_descriptions_jsonl)
    out_path = Path(args.out_jsonl)
    manifest_path = (
        Path(args.manifest_out)
        if args.manifest_out
        else out_path.with_suffix(".manifest.json")
    )

    role_paper_ids: set[str] = set()
    role_rows = 0
    for row in iter_jsonl(roles_path):
        current = paper_id(row)
        if not current:
            raise ValueError("role row has no paper_id")
        role_paper_ids.add(current)
        role_rows += 1
    if not role_paper_ids:
        raise ValueError("role-description JSONL has no papers")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(f".{out_path.name}.tmp")
    selected_ids: list[str] = []
    seen_task_ids: set[str] = set()
    source_tasks = 0
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for row in iter_jsonl(tasks_path):
                source_tasks += 1
                current = paper_id(row)
                if current not in role_paper_ids:
                    continue
                if current in seen_task_ids:
                    raise ValueError(f"duplicate selected task paper_id: {current}")
                seen_task_ids.add(current)
                selected_ids.append(current)
                output.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
        missing = role_paper_ids - seen_task_ids
        if missing:
            raise ValueError(
                f"{len(missing)} role-description paper ids are absent from task JSONL"
            )
        temporary.replace(out_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    manifest = {
        "tasks_jsonl": str(tasks_path),
        "role_descriptions_jsonl": str(roles_path),
        "out_jsonl": str(out_path),
        "source_tasks": source_tasks,
        "selected_tasks": len(selected_ids),
        "role_papers": len(role_paper_ids),
        "role_rows": role_rows,
        "task_order": "source_jsonl_order",
        "tasks_jsonl_sha256": sha256_file(tasks_path),
        "role_descriptions_jsonl_sha256": sha256_file(roles_path),
        "out_jsonl_sha256": sha256_file(out_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
