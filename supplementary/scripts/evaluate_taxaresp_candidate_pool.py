#!/usr/bin/env python3
"""Run the established TaxaResp evaluator with an explicit candidate pool.

The upstream formal-test evaluator derives its candidate universe from the
union of gold authors in the evaluated split. This adapter preserves the
upstream evaluator and model settings while injecting all author IDs from a
candidate-pool TSV into ``Stage1Dataset``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


DEFAULT_KDD_ROOT = Path(
    os.environ.get(
        "OPENTF_KDD_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
)


def parse_adapter_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--candidate-pool-tsv", required=True, type=Path)
    parser.add_argument("--kdd-root", type=Path, default=DEFAULT_KDD_ROOT)
    return parser.parse_known_args()


def load_column(
    path: Path,
    column: str,
    *,
    require_unique: bool = True,
) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(f"missing {column!r} column in {path}")
        values = [str(row.get(column) or "").strip() for row in reader]
    if not values or any(not value for value in values):
        raise ValueError(f"empty or invalid {column!r} values in {path}")
    if require_unique and len(values) != len(set(values)):
        raise ValueError(f"duplicate {column!r} values in {path}")
    return values


def option_value(arguments: list[str], option: str) -> str:
    try:
        index = arguments.index(option)
    except ValueError as exc:
        raise ValueError(f"adapter requires explicit {option}") from exc
    if index + 1 >= len(arguments):
        raise ValueError(f"missing value after {option}")
    return arguments[index + 1]


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    adapter_args, upstream_args = parse_adapter_args()
    candidate_pool_path = adapter_args.candidate_pool_tsv.resolve()
    kdd_root = adapter_args.kdd_root.resolve()
    if not candidate_pool_path.is_file():
        raise FileNotFoundError(candidate_pool_path)
    if not (kdd_root / "scripts/evaluate_stage2_cut_classifier_official.py").is_file():
        raise FileNotFoundError(f"invalid KDD root: {kdd_root}")

    candidate_author_ids = load_column(candidate_pool_path, "author_id")
    history_path = Path(
        option_value(upstream_args, "--history-author-papers-tsv")
    ).resolve()
    history_author_ids = set(
        load_column(history_path, "author_id", require_unique=False)
    )
    missing_history = [
        author_id for author_id in candidate_author_ids if author_id not in history_author_ids
    ]
    unexpected_history = sorted(history_author_ids - set(candidate_author_ids))
    if missing_history or unexpected_history:
        raise ValueError(
            "candidate/history author mismatch: "
            f"missing_history={len(missing_history)} "
            f"unexpected_history={len(unexpected_history)}"
        )

    os.chdir(kdd_root)
    sys.path.insert(0, str(kdd_root))
    from scripts import evaluate_stage2_cut_classifier_official as evaluator

    original_dataset = evaluator.Stage1Dataset
    instantiated_datasets: list[object] = []

    class CandidatePoolDataset(original_dataset):
        """Keep pool members with no profile for the current task-node subset.

        Such authors remain part of the declared candidate universe, but are
        naturally absent from rankings for nodes for which they have no linked
        historical papers. The upstream validation assumes a gold-author-only
        universe and rejects this valid condition for broad candidate pools.
        """

        missing_profile_author_count = 0

        def _validate(self) -> None:
            try:
                super()._validate()
            except ValueError as exc:
                prefix = "missing expert-node profiles for "
                message = str(exc)
                if not message.startswith(prefix):
                    raise
                self.missing_profile_author_count = int(message[len(prefix) :].split()[0])
                print(
                    "candidate_pool_authors_without_current_node_profiles="
                    f"{self.missing_profile_author_count}",
                    flush=True,
                )

    def candidate_pool_dataset(paths, *args, **kwargs):
        supplied = kwargs.pop("candidate_author_ids", None)
        if supplied is not None and set(map(str, supplied)) != set(candidate_author_ids):
            raise ValueError("upstream evaluator supplied a conflicting candidate pool")
        dataset = CandidatePoolDataset(
            paths,
            *args,
            candidate_author_ids=candidate_author_ids,
            **kwargs,
        )
        instantiated_datasets.append(dataset)
        return dataset

    evaluator.Stage1Dataset = candidate_pool_dataset
    sys.argv = [sys.argv[0], *upstream_args]
    evaluator.main()

    output_dir = Path(option_value(upstream_args, "--out-dir"))
    if not output_dir.is_absolute():
        output_dir = kdd_root / output_dir
    config_path = output_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["explicit_candidate_pool"] = {
        "path": str(candidate_pool_path),
        "sha256": sha256(candidate_pool_path),
        "author_count": len(candidate_author_ids),
        "history_author_count": len(history_author_ids),
        "authors_without_current_node_profiles": (
            int(instantiated_datasets[0].missing_profile_author_count)
            if instantiated_datasets
            else None
        ),
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_pool_tsv": str(candidate_pool_path),
                "candidate_authors": len(candidate_author_ids),
                "history_authors": len(history_author_ids),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
