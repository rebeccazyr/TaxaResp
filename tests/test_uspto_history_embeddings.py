from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.uspto_history_embeddings import merge_history_texts, seed_embedding_matrix


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_merge_history_texts_keeps_first_seen_unique_order(tmp_path: Path) -> None:
    pre2018 = tmp_path / "pre2018.jsonl"
    pre2019 = tmp_path / "pre2019.jsonl"
    output = tmp_path / "union.jsonl"
    _write_jsonl(
        pre2018,
        [
            {"id": "p1", "text": "First  patent"},
            {"id": "p2", "text": "Second patent"},
        ],
    )
    _write_jsonl(
        pre2019,
        [
            {"patent_id": "p2", "text": "Second\npatent"},
            {"patent_id": "p3", "text": "Third patent"},
        ],
    )

    stats = merge_history_texts([pre2018, pre2019], output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]

    assert [row["id"] for row in rows] == ["p1", "p2", "p3"]
    assert rows[0]["text"] == "First patent"
    assert stats["unique_records"] == 3
    assert stats["duplicate_records"] == 1
    assert stats["text_conflicts"] == 0


def test_seed_embedding_matrix_copies_only_nonzero_rows(tmp_path: Path) -> None:
    union_jsonl = tmp_path / "union.jsonl"
    seed_ids_tsv = tmp_path / "seed_ids.tsv"
    seed_npy = tmp_path / "seed.npy"
    output_npy = tmp_path / "output.npy"
    _write_jsonl(
        union_jsonl,
        [
            {"id": "p1", "text": "one"},
            {"id": "p2", "text": "two"},
            {"id": "p3", "text": "three"},
        ],
    )
    with seed_ids_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id"], delimiter="\t")
        writer.writeheader()
        writer.writerow({"id": "p2"})
        writer.writerow({"id": "p4"})
    np.save(
        seed_npy,
        np.array(
            [
                [0.5, 0.5],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )

    stats = seed_embedding_matrix(
        union_jsonl=union_jsonl,
        output_npy=output_npy,
        seed_ids_tsv=seed_ids_tsv,
        seed_embeddings_npy=seed_npy,
    )
    output = np.load(output_npy)

    assert output.shape == (3, 2)
    np.testing.assert_allclose(output[1], [0.5, 0.5])
    np.testing.assert_allclose(output[[0, 2]], 0.0)
    assert stats["copied_seed_rows"] == 1
    assert stats["remaining_zero_rows"] == 2
