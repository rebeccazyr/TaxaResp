#!/usr/bin/env python3
"""Evaluate USPTO role embeddings with raw max-weighted CPC node-union retrieval."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
)
from scripts.evaluate_untrained_taxonomy_topm_union import evaluate_split  # noqa: E402
from src.stage1_smoke_training import (  # noqa: E402
    Stage1Paths,
    extract_author_ids,
    iter_jsonl,
    load_tasks,
)
from src.uspto_role_retrieval import cpc_child_to_parents  # noqa: E402


DEFAULT_SAMPLE = Path("outputs/uspto_role_temporal_splits_with_abstracts/test_2019_500_hist_ge5.jsonl")
DEFAULT_HISTORY_DIR = Path("outputs/uspto_teamformationdata_test_2019/expert_history_inputs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--candidate-pool-sample-jsonl", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--role-descriptions-jsonl", required=True)
    parser.add_argument("--role-ids-tsv", required=True)
    parser.add_argument("--role-embeddings", required=True)
    parser.add_argument(
        "--history-author-papers-tsv",
        default=str(DEFAULT_HISTORY_DIR / "author_history_papers.tsv"),
    )
    parser.add_argument(
        "--history-ids-tsv",
        default=str(DEFAULT_HISTORY_DIR / "history_paper_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--history-embeddings",
        default=str(DEFAULT_HISTORY_DIR / "history_paper_embeddings.npy"),
    )
    parser.add_argument(
        "--history-paper-cpc-tsv",
        default=str(DEFAULT_HISTORY_DIR / "history_paper_fos_weights.tsv"),
    )
    parser.add_argument("--m-grid", default="1,3,5,10,20,50")
    parser.add_argument("--max-papers", type=int, default=10)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def load_cpc_codes(path: Path) -> set[str]:
    codes: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            code = str(row.get("fos_id") or row.get("node_id") or "").strip()
            if code:
                codes.add(code)
    return codes


def main() -> None:
    args = parse_args()
    sample_path = Path(args.sample_jsonl)
    role_path = Path(args.role_descriptions_jsonl)
    history_cpc_path = Path(args.history_paper_cpc_tsv)
    paths = Stage1Paths(
        sample_jsonl=sample_path,
        role_descriptions_jsonl=role_path,
        role_ids_tsv=Path(args.role_ids_tsv),
        role_embeddings_npy=Path(args.role_embeddings),
        history_author_papers_tsv=Path(args.history_author_papers_tsv),
        history_ids_tsv=Path(args.history_ids_tsv),
        history_embeddings_npy=Path(args.history_embeddings),
        history_paper_fos_weights_tsv=history_cpc_path,
        expert_profile_dir=Path(""),
        fos_map_tsv=Path(""),
    )
    tasks = load_tasks(
        sample_path,
        role_path,
        name_to_fos_id={},
        max_papers=args.max_papers,
    )
    if not tasks:
        raise ValueError("no USPTO tasks matched the role-description records")

    candidate_author_ids = sorted(
        {
            author_id
            for row in iter_jsonl(Path(args.candidate_pool_sample_jsonl))
            for author_id in extract_author_ids(row)
        }
    )
    if not candidate_author_ids:
        raise ValueError("USPTO candidate inventor pool is empty")

    direct_codes = load_cpc_codes(history_cpc_path)
    direct_codes.update(
        node_id
        for task in tasks
        for node_id in task.node_ids
        if node_id != "__root__" and not node_id.startswith("cpc::")
    )
    resolver = MinimalTreeResolver(cpc_child_to_parents(direct_codes))
    m_grid = [int(value) for value in str(args.m_grid).split(",") if value.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = evaluate_split(
        split_name="official_test",
        paths=paths,
        tasks=tasks,
        out_dir=out_dir,
        link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        ancestor_resolver=resolver,
        m_grid=m_grid,
        candidate_author_ids=candidate_author_ids,
    )
    config = {
        "dataset": "uspto",
        "space": "raw_text_embedding_3_small",
        "protocol": "max_weighted_minimal_tree_topm_node_union",
        "sample_jsonl": str(sample_path),
        "candidate_pool_sample_jsonl": args.candidate_pool_sample_jsonl,
        "candidate_inventors": len(candidate_author_ids),
        "evaluated_tasks": len(tasks),
        "role_descriptions_jsonl": str(role_path),
        "role_ids_tsv": args.role_ids_tsv,
        "role_embeddings": args.role_embeddings,
        "history_author_papers_tsv": args.history_author_papers_tsv,
        "history_ids_tsv": args.history_ids_tsv,
        "history_embeddings": args.history_embeddings,
        "history_paper_cpc_tsv": str(history_cpc_path),
        "direct_cpc_codes_in_resolver": len(direct_codes),
        "m_grid": m_grid,
        "summary": summary,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
