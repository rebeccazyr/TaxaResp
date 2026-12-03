#!/usr/bin/env python3
"""Prepare exact 3000/500/500 DBLP and USPTO history text unions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.grounded_history_inputs import (
    HistorySource,
    prepare_history_union,
    truncate_history_texts_in_place,
)


DEFAULT_OUT_ROOT = Path(
    "outputs/grounded_ancestor_owned_history_embeddings/"
    "together_intfloat_multilingual_e5_large_instruct"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing prepared JSONL and manifest files.",
    )
    parser.add_argument(
        "--tokenizer",
        default="intfloat/multilingual-e5-large-instruct",
        help="Tokenizer used to enforce the embedding model context limit.",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tokenizer-cache-dir", default="cache/huggingface/hub")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    try:
        from transformers import AutoTokenizer, logging as transformers_logging
    except ImportError as exc:
        raise SystemExit("Missing package `transformers`. Run: pip install transformers") from exc
    transformers_logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        cache_dir=args.tokenizer_cache_dir,
    )

    dblp_train_root = Path(
        "outputs/role_training_splits_author_count3_jsd_l0_ge0p03186_highconf2"
    )
    dblp_test_root = Path(
        "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
    )
    uspto_root = Path("outputs/uspto_role_temporal_splits_with_abstracts")

    configs = {
        "dblp": (
            HistorySource(
                label="train_3000_pre2018",
                task_jsonls=(
                    Path("outputs/stage1_grounded_ancestor_owned_inputs/dblp/train_3000.jsonl"),
                ),
                membership_tsv=(
                    dblp_train_root
                    / "train_history_paper_embeddings_inputs/author_history_papers.tsv"
                ),
                history_texts_jsonl=(
                    dblp_train_root
                    / "train_history_paper_embeddings_inputs/history_paper_texts.jsonl"
                ),
                member_column="author_id",
                paper_column="history_paper_id",
            ),
            HistorySource(
                label="validation_2018_500_pre2018",
                task_jsonls=(dblp_train_root / "test_500.jsonl",),
                membership_tsv=(
                    dblp_train_root
                    / "test_history_paper_embeddings_inputs/author_history_papers.tsv"
                ),
                history_texts_jsonl=(
                    dblp_train_root
                    / "test_history_paper_embeddings_inputs/history_paper_texts.jsonl"
                ),
                member_column="author_id",
                paper_column="history_paper_id",
            ),
            HistorySource(
                label="test_2019_500_pre2019",
                task_jsonls=(dblp_test_root / "test_500.jsonl",),
                membership_tsv=(
                    dblp_test_root / "test_history_embedding_inputs/author_history_papers.tsv"
                ),
                history_texts_jsonl=(
                    dblp_test_root / "test_history_embedding_inputs/history_paper_texts.jsonl"
                ),
                member_column="author_id",
                paper_column="history_paper_id",
            ),
        ),
        "uspto": (
            HistorySource(
                label="train_3000_and_validation_500_pre2018",
                task_jsonls=(
                    Path("outputs/stage1_grounded_ancestor_owned_inputs/uspto/train_3000.jsonl"),
                    uspto_root / "test_2018_500.jsonl",
                ),
                membership_tsv=(
                    uspto_root / "history_pre_2018/inventor_history_patents.tsv"
                ),
                history_texts_jsonl=(
                    uspto_root / "history_pre_2018/history_patent_texts.jsonl"
                ),
                member_column="inventor_id",
                paper_column="patent_id",
            ),
            HistorySource(
                label="test_2019_500_pre2019",
                task_jsonls=(uspto_root / "test_2019_500_hist_ge5.jsonl",),
                membership_tsv=(
                    uspto_root / "history_pre_2019/inventor_history_patents.tsv"
                ),
                history_texts_jsonl=(
                    uspto_root / "history_pre_2019/history_patent_texts.jsonl"
                ),
                member_column="inventor_id",
                paper_column="patent_id",
            ),
        ),
    }

    for domain, sources in configs.items():
        domain_dir = out_root / domain
        output_jsonl = domain_dir / "history_paper_texts.jsonl"
        manifest_path = domain_dir / "history_embedding_input_manifest.json"
        existing = [path for path in (output_jsonl, manifest_path) if path.exists()]
        if existing and not args.force:
            formatted = "\n".join(str(path) for path in existing)
            raise SystemExit(f"Refusing to replace existing outputs; use --force:\n{formatted}")
        manifest = prepare_history_union(sources, output_jsonl, manifest_path)
        manifest["truncation"] = truncate_history_texts_in_place(
            output_jsonl,
            tokenizer=tokenizer,
            tokenizer_name=args.tokenizer,
            max_tokens=args.max_tokens,
        )
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"domain": domain, **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
