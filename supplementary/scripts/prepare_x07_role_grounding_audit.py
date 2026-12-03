#!/usr/bin/env python3
"""Prepare deterministic role-level samples for the X07 grounding audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
DEFAULT_KDD = REPO
DATASETS = ("dblp", "uspto")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kdd-root", type=Path, default=DEFAULT_KDD)
    parser.add_argument(
        "--out-dir", type=Path, default=REPO / "outputs/x07_role_grounding_audit"
    )
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument(
        "--model-family",
        choices=("gpt5mini", "gptoss20b"),
        default="gpt5mini",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def role_dir(kdd_root: Path, dataset: str, model_family: str) -> Path:
    return (
        kdd_root
        / "outputs"
        / f"{dataset}_role_descriptions_{model_family}_grounded_ancestor_owned"
        / "test_2019_500_hist_ge5"
    )


def prompt_source_text(prompt: str) -> str:
    match = re.search(
        r"Title/abstract:\n(?P<text>.*?)\n\n(?:Target )?Taxonomy nodes:",
        prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        raise ValueError("Could not extract title/abstract from prompt")
    return match.group("text").strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def node_type(row: dict[str, Any]) -> str:
    if bool(row.get("is_root")):
        return "root"
    if bool(row.get("is_direct")):
        return "direct"
    return "ancestor_connector"


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_samples: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "unit": "one generated task-node role",
        "sampling": "uniform without replacement over all formal 2019 test roles",
        "sample_size_per_dataset": args.sample_size,
        "seed": args.seed,
        "model_family": args.model_family,
        "datasets": {},
    }

    for dataset_index, dataset in enumerate(DATASETS):
        directory = role_dir(args.kdd_root, dataset, args.model_family)
        roles_path = directory / "stage1_task_node_role_descriptions.jsonl"
        prompts_path = directory / "stage1_task_node_role_prompts.jsonl"
        config_path = directory / "run_config.json"
        roles = read_jsonl(roles_path)
        prompts = read_jsonl(prompts_path)
        prompt_by_task: dict[str, dict[str, Any]] = {}
        for prompt_row in prompts:
            prompt_by_task.setdefault(str(prompt_row["paper_id"]), prompt_row)

        if len(roles) < args.sample_size:
            raise ValueError(f"{dataset} has only {len(roles)} roles")
        rng = random.Random(args.seed + dataset_index)
        sampled_indices = sorted(rng.sample(range(len(roles)), args.sample_size))

        dataset_samples: list[dict[str, Any]] = []
        for sample_number, source_index in enumerate(sampled_indices, start=1):
            role = roles[source_index]
            task_id = str(role["paper_id"])
            prompt_row = prompt_by_task[task_id]
            source_text = prompt_source_text(str(prompt_row["prompt"]))
            evidence = [str(value) for value in role.get("evidence_from_abstract", [])]
            item = {
                "audit_id": f"{dataset.upper()}-{sample_number:02d}",
                "dataset": dataset.upper(),
                "source_row_index_0based": source_index,
                "task_id": task_id,
                "title": str(prompt_row.get("title") or ""),
                "node_id": str(role["node_id"]),
                "node_name": str(role.get("node_name") or ""),
                "node_type": node_type(role),
                "tree_parent_node_ids": role.get("tree_parent_node_ids", []),
                "direct_descendant_node_names": role.get(
                    "direct_descendant_node_names", []
                ),
                "source_text": source_text,
                "role_description": str(role.get("role_description") or ""),
                "evidence_from_abstract": evidence,
                "all_evidence_exact_substrings": bool(evidence)
                and all(span in source_text for span in evidence),
                "support_label": "",
                "node_relevant": "",
                "identity_leakage": "",
                "rationale": "",
            }
            dataset_samples.append(item)
            all_samples.append(item)

        manifest["datasets"][dataset] = {
            "role_frame_size": len(roles),
            "role_frame_node_types": dict(Counter(node_type(row) for row in roles)),
            "sample_node_types": dict(
                Counter(row["node_type"] for row in dataset_samples)
            ),
            "roles_path": str(roles_path),
            "roles_sha256": sha256(roles_path),
            "prompts_path": str(prompts_path),
            "prompts_sha256": sha256(prompts_path),
            "run_config": json.loads(config_path.read_text(encoding="utf-8")),
        }

    jsonl_path = args.out_dir / "audit_items.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in all_samples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    tsv_fields = [
        "audit_id",
        "dataset",
        "source_row_index_0based",
        "task_id",
        "title",
        "node_id",
        "node_name",
        "node_type",
        "role_description",
        "evidence_from_abstract",
        "all_evidence_exact_substrings",
        "support_label",
        "node_relevant",
        "identity_leakage",
        "rationale",
    ]
    tsv_path = args.out_dir / "audit_annotations.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tsv_fields, delimiter="\t")
        writer.writeheader()
        for row in all_samples:
            output_row = {field: row.get(field, "") for field in tsv_fields}
            output_row["evidence_from_abstract"] = json.dumps(
                row["evidence_from_abstract"], ensure_ascii=False
            )
            writer.writerow(output_row)

    (args.out_dir / "sampling_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
