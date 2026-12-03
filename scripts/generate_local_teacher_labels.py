#!/usr/bin/env python3
"""Generate Stage-2 local-teacher edge labels from fixed Stage-1 scores.

Each task node independently chooses its highest-scoring gold author among
authors with valid node evidence.  An edge is labeled as a cut exactly when
its two endpoint owners differ.  Edges with an unsupported endpoint are
retained as context-only tree edges with ``loss_mask=0`` and a non-empty
``skip_reason``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import (  # noqa: E402
    GPT5_MINI_MIN_TREE_TRAIN,
    file_sha256,
    load_role_rows_by_paper,
    paths_from_args,
    task_node_expert_scores,
    tree_nodes_and_edges,
)
from scripts.evaluate_stage1_trained_topm_union import load_model  # noqa: E402
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_train_paths  # noqa: E402
from src.stage1_smoke_training import load_fos_name_to_id, load_tasks  # noqa: E402
from src.stage2_responsibility_ablations import (  # noqa: E402
    local_teacher_edge_labels,
)


def parse_args() -> argparse.Namespace:
    defaults = canonical_train_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(
            GPT5_MINI_MIN_TREE_TRAIN
            / "stage1_task_node_role_descriptions.jsonl"
        ),
    )
    parser.add_argument(
        "--role-ids-tsv",
        default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--role-embeddings",
        default=str(GPT5_MINI_MIN_TREE_TRAIN / "role_description_embeddings.npy"),
    )
    parser.add_argument(
        "--history-author-papers-tsv",
        default=str(defaults.history_author_papers_tsv),
    )
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument(
        "--history-embeddings",
        default=str(defaults.history_embeddings_npy),
    )
    parser.add_argument(
        "--history-paper-fos-weights-tsv",
        default=str(defaults.history_paper_fos_weights_tsv),
    )
    parser.add_argument(
        "--expert-profile-dir",
        default=str(defaults.expert_profile_dir),
    )
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument(
        "--taxonomy-edges",
        default="../data/dblp/13.FieldOfStudyChildren.nt",
    )
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="max_weighted",
    )
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        default=(
            "outputs/oracle_cut_selected_stage1_grounded_gpt5mini_openai1536/"
            "dblp/train_3000/local_teacher"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = paths_from_args(args)
    taxonomy_edges = Path(args.taxonomy_edges)
    stage1_checkpoint = Path(args.stage1_checkpoint)
    required = [
        *asdict(paths).values(),
        taxonomy_edges,
        stage1_checkpoint,
    ]
    missing = [str(path) for path in required if path and not Path(path).exists()]
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name_to_fos_id = load_fos_name_to_id(paths.fos_map_tsv)
    tasks = load_tasks(
        paths.sample_jsonl,
        paths.role_descriptions_jsonl,
        name_to_fos_id,
        max_papers=args.max_papers,
    )
    role_rows_by_paper = load_role_rows_by_paper(paths.role_descriptions_jsonl)
    resolver = MinimalTreeResolver(load_child_to_parents(taxonomy_edges))
    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=tasks,
        link_mode="minimal_tree",
        node_weight_mode=args.node_weight_mode,
        ancestor_resolver=resolver,
        include_root_node=False,
        root_queries=None,
    )
    device = torch.device(args.device)
    projection_model = load_model(stage1_checkpoint, assigner.input_dim, device)

    summary_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    node_owner_rows: list[dict[str, object]] = []
    per_paper_rows: list[dict[str, object]] = []
    for paper_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(role_rows)
        task_skip_reason = ""
        scores: dict[tuple[str, str], float] = {}
        valid_counts: dict[str, int] = {}
        if not nodes:
            task_skip_reason = "missing_role_rows"
        elif len(edges) != max(0, len(nodes) - 1):
            task_skip_reason = "role_edges_do_not_form_tree"
        else:
            scores, valid_counts = task_node_expert_scores(
                task,
                assigner,
                projection_model=projection_model,
                device=device,
            )

        labels = local_teacher_edge_labels(
            nodes=nodes,
            edges=edges,
            gold_authors=task.author_ids,
            scores=scores,
        )
        cut_count = sum(labels.edge_labels.values())
        for parent, child in edges:
            edge = (parent, child)
            skip_reason = (
                task_skip_reason
                or labels.edge_skip_reasons.get(edge, "")
            )
            context_only = int(
                not task_skip_reason and edge in labels.edge_skip_reasons
            )
            edge_rows.append(
                {
                    "paper_id": task.paper_id,
                    "parent_node_id": parent,
                    "parent_node_name": row_by_node.get(parent, {}).get(
                        "node_name", ""
                    ),
                    "child_node_id": child,
                    "child_node_name": row_by_node.get(child, {}).get(
                        "node_name", ""
                    ),
                    "label_cut": labels.edge_labels.get(edge, 0),
                    "parent_local_owner_id": labels.node_owners.get(parent, ""),
                    "child_local_owner_id": labels.node_owners.get(child, ""),
                    "loss_mask": 0 if context_only else int(not bool(skip_reason)),
                    "context_only": context_only,
                    "skip_reason": skip_reason,
                }
            )
        for node_id in nodes:
            node_owner_rows.append(
                {
                    "paper_id": task.paper_id,
                    "node_id": node_id,
                    "node_name": row_by_node.get(node_id, {}).get(
                        "node_name", ""
                    ),
                    "local_owner_id": labels.node_owners.get(node_id, ""),
                    "local_owner_score": (
                        f"{labels.node_owner_scores[node_id]:.10g}"
                        if node_id in labels.node_owner_scores
                        else ""
                    ),
                    "valid_gold_candidate_count": valid_counts.get(node_id, 0),
                    "skip_reason": (
                        task_skip_reason
                        or (
                            ""
                            if node_id in labels.node_owners
                            else "empty_positive_candidate_set"
                        )
                    ),
                }
            )
        effective_edges = 0 if task_skip_reason else labels.effective_edge_count
        summary_row = {
            "paper_index": paper_idx,
            "paper_id": task.paper_id,
            "team_size": len(task.author_ids),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes_with_local_owner": len(labels.node_owners),
            "effective_edge_count": effective_edges,
            "effective_edge_ratio": (
                effective_edges / len(edges) if edges else 0.0
            ),
            "cut_count": cut_count if not task_skip_reason else 0,
            "keep_count": (
                effective_edges - cut_count if not task_skip_reason else 0
            ),
            "skip_reason": task_skip_reason,
        }
        summary_rows.append(summary_row)
        per_paper_rows.append(
            {
                **summary_row,
                "gold_author_ids": list(task.author_ids),
                "node_local_owners": {
                    node_id: labels.node_owners[node_id]
                    for node_id in nodes
                    if node_id in labels.node_owners
                },
                "cut_edges": [
                    {
                        "parent_node_id": parent,
                        "child_node_id": child,
                    }
                    for (parent, child), label in labels.edge_labels.items()
                    if label == 1 and not task_skip_reason
                ],
                "skipped_edges": [
                    {
                        "parent_node_id": parent,
                        "child_node_id": child,
                        "skip_reason": reason,
                    }
                    for (parent, child), reason in labels.edge_skip_reasons.items()
                ],
            }
        )
        if paper_idx % 25 == 0 or paper_idx == len(tasks):
            print(
                f"local_teacher_progress tasks={paper_idx}/{len(tasks)}",
                flush=True,
            )

    write_tsv(out_dir / "summary.tsv", summary_rows)
    write_tsv(out_dir / "edge_labels.tsv", edge_rows)
    write_tsv(out_dir / "node_local_owners.tsv", node_owner_rows)
    with (out_dir / "per_paper.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_paper_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_edges = sum(int(row["edge_count"]) for row in summary_rows)
    effective_edges = sum(
        int(row["effective_edge_count"]) for row in summary_rows
    )
    cut_edges = sum(int(row["cut_count"]) for row in summary_rows)
    run_config = {
        "teacher": "local_node_argmax",
        "definition": (
            "each task node independently selects its highest-scoring supported "
            "gold author; an edge is cut iff its two local owners differ"
        ),
        "unsupported_edge_policy": (
            "retain the edge for hierarchy context with loss_mask=0 when "
            "either endpoint has an empty positive gold-author candidate set"
        ),
        "tie_break": "source gold-author order",
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "taxonomy_edges": str(taxonomy_edges),
        "stage1_checkpoint": str(stage1_checkpoint),
        "stage1_checkpoint_sha256": file_sha256(stage1_checkpoint),
        "score_space": "stage1_projected_cosine",
        "node_weight_mode": args.node_weight_mode,
        "device": args.device,
        "max_papers": args.max_papers,
        "papers_requested": len(tasks),
        "papers_with_valid_tree": sum(
            not bool(row["skip_reason"]) for row in summary_rows
        ),
        "total_edges": total_edges,
        "effective_edges": effective_edges,
        "effective_edge_ratio": (
            effective_edges / total_edges if total_edges else 0.0
        ),
        "cut_edges": cut_edges,
        "keep_edges": effective_edges - cut_edges,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_config, ensure_ascii=False, indent=2), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
