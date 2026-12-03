"""Prepare exact-scope, deduplicated history text unions for embedding."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class HistorySource:
    label: str
    task_jsonls: tuple[Path, ...]
    membership_tsv: Path
    history_texts_jsonl: Path
    member_column: str
    paper_column: str


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                yield json.loads(line)


def task_member_ids(paths: tuple[Path, ...]) -> tuple[set[str], int]:
    member_ids: set[str] = set()
    task_count = 0
    for path in paths:
        for row in iter_jsonl(path):
            task_count += 1
            raw_ids = row.get("team_author_ids") or row.get("team_inventor_ids") or []
            member_ids.update(str(value) for value in raw_ids if str(value).strip())
    return member_ids, task_count


def selected_history_papers(
    path: Path,
    *,
    member_column: str,
    paper_column: str,
    selected_members: set[str],
) -> tuple[set[str], set[str], int, int]:
    paper_ids: set[str] = set()
    matched_members: set[str] = set()
    rows_scanned = 0
    selected_edges = 0
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"Missing TSV header: {path}")
        missing = {member_column, paper_column} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        for row in reader:
            rows_scanned += 1
            member_id = str(row.get(member_column) or "")
            if member_id not in selected_members:
                continue
            paper_id = str(row.get(paper_column) or "")
            if not paper_id:
                continue
            selected_edges += 1
            matched_members.add(member_id)
            paper_ids.add(paper_id)
    return paper_ids, matched_members, rows_scanned, selected_edges


def prepare_history_union(
    sources: tuple[HistorySource, ...],
    output_jsonl: Path,
    manifest_path: Path,
) -> dict:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_tmp = output_jsonl.with_suffix(output_jsonl.suffix + ".tmp")
    seen_text_hashes: dict[str, str] = {}
    source_summaries: list[dict] = []

    with output_tmp.open("w", encoding="utf-8") as output:
        for source in sources:
            selected_members, task_count = task_member_ids(source.task_jsonls)
            (
                selected_papers,
                matched_members,
                mapping_rows,
                selected_edges,
            ) = selected_history_papers(
                source.membership_tsv,
                member_column=source.member_column,
                paper_column=source.paper_column,
                selected_members=selected_members,
            )

            source_text_ids: set[str] = set()
            text_rows_scanned = 0
            newly_written = 0
            duplicates = 0
            for row in iter_jsonl(source.history_texts_jsonl):
                text_rows_scanned += 1
                paper_id = str(row.get("id") or row.get("paper_id") or row.get("patent_id") or "")
                if paper_id not in selected_papers:
                    continue
                text = " ".join(str(row.get("text") or "").split())
                if not text:
                    continue
                source_text_ids.add(paper_id)
                text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                previous_hash = seen_text_hashes.get(paper_id)
                if previous_hash is not None:
                    if previous_hash != text_hash:
                        raise ValueError(
                            f"Conflicting history text for paper {paper_id} in {source.label}"
                        )
                    duplicates += 1
                    continue
                seen_text_hashes[paper_id] = text_hash
                output.write(
                    json.dumps(
                        {"id": paper_id, "paper_id": paper_id, "text": text},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                newly_written += 1

            missing_text_ids = selected_papers - source_text_ids
            source_summaries.append(
                {
                    "label": source.label,
                    "task_jsonls": [str(path) for path in source.task_jsonls],
                    "task_count": task_count,
                    "selected_members": len(selected_members),
                    "matched_members": len(matched_members),
                    "members_without_history_edges": len(selected_members - matched_members),
                    "membership_tsv": str(source.membership_tsv),
                    "membership_rows_scanned": mapping_rows,
                    "selected_history_edges": selected_edges,
                    "selected_history_papers": len(selected_papers),
                    "history_texts_jsonl": str(source.history_texts_jsonl),
                    "history_text_rows_scanned": text_rows_scanned,
                    "selected_history_papers_with_text": len(source_text_ids),
                    "selected_history_papers_without_text": len(missing_text_ids),
                    "new_union_rows": newly_written,
                    "duplicate_union_rows": duplicates,
                }
            )

    output_tmp.replace(output_jsonl)
    manifest = {
        "output_jsonl": str(output_jsonl),
        "union_rows": len(seen_text_hashes),
        "duplicate_ids": 0,
        "sources": source_summaries,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def truncate_history_texts_in_place(
    path: Path,
    *,
    tokenizer,
    tokenizer_name: str,
    max_tokens: int,
) -> dict:
    """Truncate only over-limit texts to an exact tokenizer-aligned prefix."""
    output_tmp = path.with_suffix(path.suffix + ".truncate.tmp")
    rows = 0
    truncated_rows = 0
    max_original_tokens = 0
    max_output_tokens = 0
    total_original_tokens = 0
    total_output_tokens = 0

    def write_batch(output, batch: list[dict]) -> None:
        nonlocal rows
        nonlocal truncated_rows
        nonlocal max_original_tokens
        nonlocal max_output_tokens
        nonlocal total_original_tokens
        nonlocal total_output_tokens

        texts = [str(row.get("text") or "") for row in batch]
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            return_length=True,
            verbose=False,
        )
        original_lengths = [int(value) for value in encoded["length"]]
        output_lengths = list(original_lengths)
        long_indices = [
            index for index, length in enumerate(original_lengths) if length > max_tokens
        ]
        if long_indices:
            long_texts = [texts[index] for index in long_indices]
            truncated = tokenizer(
                long_texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_tokens,
                return_offsets_mapping=True,
                verbose=False,
            )
            prefixes: list[str] = []
            for text, offsets in zip(long_texts, truncated["offset_mapping"]):
                end_offset = max(end for start, end in offsets if end > start)
                prefixes.append(text[:end_offset].rstrip())
            prefix_lengths = tokenizer(
                prefixes,
                add_special_tokens=True,
                truncation=False,
                return_length=True,
                verbose=False,
            )["length"]
            for source_index, prefix, raw_length in zip(
                long_indices, prefixes, prefix_lengths
            ):
                output_length = int(raw_length)
                while output_length > max_tokens and prefix:
                    prefix = prefix[:-1].rstrip()
                    output_length = len(
                        tokenizer.encode(
                            prefix,
                            add_special_tokens=True,
                            truncation=False,
                            verbose=False,
                        )
                    )
                if output_length > max_tokens:
                    raise ValueError(
                        f"Tokenizer-aligned truncation still exceeds {max_tokens} tokens "
                        f"for row id={batch[source_index].get('id')}: {output_length}"
                    )
                batch[source_index]["text"] = prefix
                output_lengths[source_index] = output_length
                truncated_rows += 1

        rows += len(batch)
        max_original_tokens = max(max_original_tokens, max(original_lengths, default=0))
        max_output_tokens = max(max_output_tokens, max(output_lengths, default=0))
        total_original_tokens += sum(original_lengths)
        total_output_tokens += sum(output_lengths)
        for row in batch:
            output.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    with output_tmp.open("w", encoding="utf-8") as output:
        batch: list[dict] = []
        for row in iter_jsonl(path):
            batch.append(row)
            if len(batch) >= 2048:
                write_batch(output, batch)
                batch = []
        if batch:
            write_batch(output, batch)

    output_tmp.replace(path)
    return {
        "tokenizer": tokenizer_name,
        "max_tokens": max_tokens,
        "rows": rows,
        "truncated_rows": truncated_rows,
        "max_original_tokens": max_original_tokens,
        "max_output_tokens": max_output_tokens,
        "total_original_tokens": total_original_tokens,
        "total_output_tokens": total_output_tokens,
    }
