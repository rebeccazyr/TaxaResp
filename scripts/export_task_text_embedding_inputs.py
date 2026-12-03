#!/usr/bin/env python3
"""Export title-plus-abstract task text JSONL for embedding baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--max-papers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    with Path(args.sample_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            paper_id = str(record.get("id") or record.get("paper_id") or record.get("patent_id") or "")
            title = " ".join(str(record.get("title") or "").split())
            abstract = " ".join(str(record.get("abstract") or "").split())
            if not paper_id or not (title or abstract):
                continue
            text_parts = []
            if title:
                text_parts.append(f"Title: {title}")
            if abstract:
                text_parts.append(f"Abstract: {abstract}")
            rows.append({"id": paper_id, "paper_id": paper_id, "text": "\n".join(text_parts)})
            if args.max_papers > 0 and len(rows) >= args.max_papers:
                break
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"out_jsonl": str(out_path), "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
