#!/usr/bin/env python3
"""Apply a trained Stage-2 edge-cut classifier to the official KDD test split."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_stage1_full_node_assignment import load_model as load_stage1_model  # noqa: E402
from scripts.evaluate_stage1_full_node_assignment import safe_div  # noqa: E402
from scripts.evaluate_stage1_trained_topm_union import TrainedTopMUnionEvaluator  # noqa: E402
from scripts.evaluate_taxaresp_gain_dist_cut_official import (  # noqa: E402
    assign_region_owners,
    connected_components,
    node_rankings,
    paths_from_args,
    score_regions,
    tree_nodes_and_edges,
)
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (  # noqa: E402
    MinimalTreeResolver,
    UntrainedTaxonomyAssigner,
    load_child_to_parents,
    write_tsv,
)
from scripts.train_stage1 import canonical_official_test_paths  # noqa: E402
from src.stage2_assignment_aware import decode_assignment_aware  # noqa: E402
from src.stage1_smoke_training import (
    Stage1Dataset,
    choose_device,
    load_fos_name_to_id,
    load_tasks,
)  # noqa: E402
from src.stage2_cut_training import predict_stage2_cut_edges  # noqa: E402
from src.stage2_responsibility_ablations import (  # noqa: E402
    merge_owner_responsibilities,
    select_independent_region_owners,
)


GPT5_MINI_MIN_TREE_TEST = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
)
DEFAULT_MODEL_DIR = Path("outputs/stage2_training/tree_passing_train5000_gpt5mini_untrained_v1")
DEFAULT_STAGE1_CHECKPOINT = Path(
    "outputs/stage1_training/"
    "minimal_tree_v3_retrieval_gpt5mini_role_only_lse_mil_pu_v6_"
    "citation_safe_cached_lr3e-5_reg1e-2/checkpoints/checkpoint_epoch_0003.pt"
)


class ProjectedTaxonomyAssigner:
    """Adapter exposing trained Stage-1 projected retrieval to the region scorer."""

    def __init__(self, evaluator: TrainedTopMUnionEvaluator) -> None:
        self.evaluator = evaluator
        self.author_ids = list(evaluator.dataset.author_ids)
        self.author_to_col = {author_id: idx for idx, author_id in enumerate(self.author_ids)}
        self.node_matrix_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.root_matrix_cache: tuple[np.ndarray, np.ndarray] | None = None

    def role_query(self, role_record_id: str) -> np.ndarray:
        return self.evaluator.role_query(role_record_id)

    def node_author_matrix(self, node_id: str) -> tuple[np.ndarray, np.ndarray]:
        if node_id == "__root__":
            return self.root_author_matrix()
        cached = self.node_matrix_cache.get(node_id)
        if cached is not None:
            return cached
        author_ids, matrix = self.evaluator.node_author_matrix(node_id)
        cols = np.asarray([self.author_to_col[author_id] for author_id in author_ids], dtype=np.int32)
        self.node_matrix_cache[node_id] = (cols, matrix)
        return self.node_matrix_cache[node_id]

    def root_author_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        if self.root_matrix_cache is not None:
            return self.root_matrix_cache
        cols: list[int] = []
        raw_vectors: list[np.ndarray] = []
        dataset = self.evaluator.dataset
        for author_id in self.author_ids:
            history_indices = dataset.author_history_indices.get(author_id, [])
            if not history_indices:
                continue
            raw_vectors.append(dataset.history_embeddings[history_indices].mean(axis=0).astype(np.float32))
            cols.append(self.author_to_col[author_id])
        if raw_vectors:
            with torch.no_grad():
                raw = torch.from_numpy(np.vstack(raw_vectors)).to(self.evaluator.device)
                matrix = F.normalize(self.evaluator.model.expert_proj(raw), dim=-1).cpu().numpy().astype(np.float32)
            col_array = np.asarray(cols, dtype=np.int32)
        else:
            col_array = np.zeros((0,), dtype=np.int32)
            matrix = np.zeros(
                (0, self.evaluator.model.expert_proj.out_features),
                dtype=np.float32,
            )
        self.root_matrix_cache = (col_array, matrix)
        return self.root_matrix_cache


def rank_assigned_owners(
    selected: list[tuple[int, str, float]],
) -> list[tuple[str, float, int]]:
    """Rank only owners selected by the global unique-owner assignment."""
    ordered = sorted(selected, key=lambda item: (-float(item[2]), int(item[0]), str(item[1])))
    return [(str(expert_id), float(score), int(region_idx)) for region_idx, expert_id, score in ordered]


def parse_float_grid(text: str) -> tuple[float, ...]:
    values = tuple(sorted({float(item.strip()) for item in text.split(",") if item.strip()}))
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise argparse.ArgumentTypeError("assignment extra thresholds must lie in [0,1]")
    return values


def parse_args() -> argparse.Namespace:
    defaults = canonical_official_test_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-label", default="official_test")
    parser.add_argument("--sample-jsonl", default=str(defaults.sample_jsonl))
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(GPT5_MINI_MIN_TREE_TEST / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument("--role-ids-tsv", default=str(GPT5_MINI_MIN_TREE_TEST / "role_description_embedding_ids.tsv"))
    parser.add_argument("--role-embeddings", default=str(GPT5_MINI_MIN_TREE_TEST / "role_description_embeddings.npy"))
    parser.add_argument("--history-author-papers-tsv", default=str(defaults.history_author_papers_tsv))
    parser.add_argument("--history-ids-tsv", default=str(defaults.history_ids_tsv))
    parser.add_argument("--history-embeddings", default=str(defaults.history_embeddings_npy))
    parser.add_argument("--history-paper-fos-weights-tsv", default=str(defaults.history_paper_fos_weights_tsv))
    parser.add_argument("--expert-profile-dir", default=str(defaults.expert_profile_dir))
    parser.add_argument("--fos-map-tsv", default=str(defaults.fos_map_tsv))
    parser.add_argument("--taxonomy-edges", default="../data/dblp/13.FieldOfStudyChildren.nt")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--stage1-checkpoint", default=str(DEFAULT_STAGE1_CHECKPOINT))
    parser.add_argument(
        "--score-space",
        choices=("projected_cosine", "raw_cosine"),
        default="projected_cosine",
    )
    parser.add_argument(
        "--expert-profile-mode",
        choices=("node_conditioned", "global"),
        default="node_conditioned",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help=(
            "Skip the learned Stage-2 cut model and treat every taxonomy node as "
            "a singleton responsibility region before the same Hungarian assignment."
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--owner-decoder",
        choices=("hungarian", "independent"),
        default="hungarian",
        help=(
            "Assign predicted regions either injectively with Hungarian matching "
            "or independently with one argmax per region. Independent decoding "
            "keeps cuts/regions fixed and merges repeated-owner responsibilities "
            "before team and structure evaluation."
        ),
    )
    parser.add_argument(
        "--assignment-aware",
        action="store_true",
        help="Jointly rerank k-best cut configurations by cut confidence and Hungarian assignment quality.",
    )
    parser.add_argument("--assignment-eta", type=float, default=0.0)
    parser.add_argument("--assignment-beam-size", type=int, default=256)
    parser.add_argument(
        "--assignment-extra-thresholds",
        type=parse_float_grid,
        default=parse_float_grid("0.3,0.4,0.5,0.6,0.7"),
    )
    parser.add_argument("--candidate-top-m", type=int, default=20)
    parser.add_argument(
        "--node-weight-mode",
        choices=("unweighted", "weighted", "max_weighted"),
        default="unweighted",
        help="Expert-node history aggregation; pass max_weighted for the grounded GPT-5-mini pipeline.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--out-dir",
        default="outputs/stage2_training/tree_passing_train5000_gpt5mini_untrained_v1_official_test_topm20_sum",
    )
    return parser.parse_args()


def summarize(
    rows: list[Mapping[str, object]],
    args: argparse.Namespace,
    assigner: ProjectedTaxonomyAssigner,
) -> dict[str, object]:
    hits = sum(int(row["hits_dedup"]) for row in rows)
    pred = sum(int(row["pred_size_dedup"]) for row in rows)
    gold = sum(int(row["gold_team_size"]) for row in rows)
    raw_hits = sum(int(row["raw_hits"]) for row in rows)
    raw_pred = sum(int(row["pred_size_raw"]) for row in rows)
    micro_p = safe_div(hits, pred)
    micro_r = safe_div(hits, gold)
    micro_f1 = safe_div(2.0 * micro_p * micro_r, micro_p + micro_r)
    threshold_label = str(args.threshold).replace(".", "p")
    method = (
        f"stage1_only_singleton_regions_topm{args.candidate_top_m}_sum"
        if args.stage1_only
        else (
            f"stage2_{args.model_type}_assignment_aware_eta{str(args.assignment_eta).replace('.', 'p')}_"
            f"beam{args.assignment_beam_size}_topm{args.candidate_top_m}_sum"
            if args.assignment_aware
            else f"stage2_{args.model_type}_threshold{threshold_label}_topm{args.candidate_top_m}_sum"
        )
    )
    if args.owner_decoder == "independent":
        method += "_independent_owner"
    result = {
        "split": args.split_label,
        "method": method,
        "papers": len(rows),
        "incomplete_papers": sum(int(row["incomplete_region_count"]) > 0 for row in rows),
        "incomplete_regions": sum(int(row["incomplete_region_count"]) for row in rows),
        "candidate_authors": len(assigner.author_ids),
        "micro_precision_dedup": micro_p,
        "micro_recall_dedup": micro_r,
        "micro_f1_dedup": micro_f1,
        "macro_precision_dedup": float(np.mean([float(row["precision_dedup"]) for row in rows])),
        "macro_recall_dedup": float(np.mean([float(row["recall_dedup"]) for row in rows])),
        "macro_f1_dedup": float(np.mean([float(row["f1_dedup"]) for row in rows])),
        "raw_region_assignment_precision": safe_div(raw_hits, raw_pred),
        "avg_pred_size_dedup": safe_div(pred, len(rows)),
        "avg_assigned_regions": safe_div(raw_pred, len(rows)),
        "duplicate_region_owner_assignments": sum(
            int(row["pred_size_raw"]) - int(row["pred_size_dedup"])
            for row in rows
        ),
        "papers_with_duplicate_region_owners": sum(
            int(row["pred_size_raw"]) > int(row["pred_size_dedup"])
            for row in rows
        ),
        "avg_pred_region_count": float(np.mean([int(row["pred_region_count"]) for row in rows])),
        "avg_gold_team_size": safe_div(gold, len(rows)),
        "size_mae": float(
            np.mean(
                [
                    abs(int(row["pred_size_dedup"]) - int(row["gold_team_size"]))
                    for row in rows
                ]
            )
        ),
        "total_pred_dedup": pred,
        "total_gold": gold,
        "total_hits_dedup": hits,
        "candidate_top_m": args.candidate_top_m,
        "region_score_mode": "sum",
        "cut_threshold": "" if args.stage1_only else args.threshold,
        "assignment_aware": int(args.assignment_aware),
        "assignment_eta": args.assignment_eta if args.assignment_aware else "",
        "assignment_beam_size": args.assignment_beam_size if args.assignment_aware else "",
        "avg_joint_candidate_count": (
            float(np.mean([int(row["joint_candidate_count"]) for row in rows]))
            if args.assignment_aware
            else ""
        ),
        "avg_map_hamming_distance": (
            float(np.mean([int(row["map_hamming_distance"]) for row in rows]))
            if args.assignment_aware
            else ""
        ),
        "stage1_checkpoint": (
            args.stage1_checkpoint if args.score_space == "projected_cosine" else ""
        ),
        "score_space": args.score_space,
        "expert_profile_mode": args.expert_profile_mode,
        "owner_decoder": args.owner_decoder,
        "ranking_source": (
            "independent_region_argmax_merged_by_owner"
            if args.owner_decoder == "independent"
            else "hungarian_assigned_region_owners_only"
        ),
    }
    for k in (2, 5, 10):
        result.update(
            {
                f"macro_precision_at_{k}": float(np.mean([float(row[f"precision_at_{k}"]) for row in rows])),
                f"macro_recall_at_{k}": float(np.mean([float(row[f"recall_at_{k}"]) for row in rows])),
                f"macro_f1_at_{k}": float(np.mean([float(row[f"f1_at_{k}"]) for row in rows])),
                f"hits_at_{k}": sum(int(row[f"hits_at_{k}"]) for row in rows),
                f"papers_with_fewer_than_{k}_predictions": sum(
                    int(row["ranked_size"]) < k for row in rows
                ),
            }
        )
    return result


def main() -> None:
    args = parse_args()
    if args.assignment_eta < 0.0:
        raise SystemExit("--assignment-eta must be non-negative")
    if args.assignment_beam_size < 1:
        raise SystemExit("--assignment-beam-size must be at least 1")
    if args.assignment_aware and args.stage1_only:
        raise SystemExit("--assignment-aware cannot be combined with --stage1-only")
    if args.assignment_aware and args.owner_decoder == "independent":
        raise SystemExit(
            "--owner-decoder independent cannot be combined with --assignment-aware; "
            "the independent-owner ablation must preserve the fixed-threshold cuts"
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_from_args(args)
    model_dir = Path(args.model_dir)
    checkpoint = Path(args.checkpoint) if args.checkpoint else model_dir / "best_model.pt"
    stage1_checkpoint = Path(args.stage1_checkpoint)
    model_config_path = model_dir / "run_config.json"

    missing = [str(path) for path in asdict(paths).values() if path and not Path(path).exists()]
    required_model_paths = () if args.stage1_only else (checkpoint, model_config_path)
    required_paths = [Path(args.taxonomy_edges), *required_model_paths]
    if args.score_space == "projected_cosine":
        required_paths.append(stage1_checkpoint)
    missing.extend(str(path) for path in required_paths if not path.exists())
    if missing:
        for path in missing:
            print(f"missing_required_path: {path}", file=sys.stderr)
        raise SystemExit(2)

    if args.stage1_only:
        model_run_config: dict[str, object] = {"config": {"model_type": "stage1_only"}}
        model_type = "stage1_only"
        edge_rows: list[dict[str, object]] = []
    else:
        model_run_config = json.loads(model_config_path.read_text(encoding="utf-8"))
        train_config = model_run_config["config"]
        model_type = str(train_config.get("model_type", "mlp"))
        edge_rows = predict_stage2_cut_edges(
            role_descriptions_jsonl=paths.role_descriptions_jsonl,
            role_ids_tsv=paths.role_ids_tsv,
            role_embeddings_npy=paths.role_embeddings_npy,
            checkpoint_path=checkpoint,
            model_type=model_type,
            hidden_dim=int(train_config["hidden_dim"]),
            tree_passes=int(train_config.get("tree_passes", 1)),
            dropout=float(train_config["dropout"]),
            batch_size=args.batch_size,
            device_name=args.device,
            threshold=args.threshold,
        )
    args.model_type = model_type
    predictions_by_paper: dict[str, dict[tuple[str, str], float]] = {}
    for row in edge_rows:
        predictions_by_paper.setdefault(str(row["paper_id"]), {})[
            (str(row["parent_node_id"]), str(row["child_node_id"]))
        ] = float(row["pred_score"])

    if args.score_space == "projected_cosine":
        stage1_dataset = Stage1Dataset(
            paths,
            max_papers=args.max_papers,
            node_link_mode="minimal_tree",
            node_weight_mode=args.node_weight_mode,
            expert_profile_mode=args.expert_profile_mode,
            taxonomy_edges=Path(args.taxonomy_edges),
        )
        tasks = stage1_dataset.tasks
    else:
        tasks = load_tasks(
            paths.sample_jsonl,
            paths.role_descriptions_jsonl,
            load_fos_name_to_id(paths.fos_map_tsv),
            max_papers=args.max_papers,
        )
    role_rows_by_paper: dict[str, list[dict]] = {}
    with paths.role_descriptions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            role_rows_by_paper.setdefault(str(row["paper_id"]), []).append(row)

    stage1_device = choose_device(args.device)
    if args.score_space == "projected_cosine":
        checkpoint_config = torch.load(
            stage1_checkpoint,
            map_location="cpu",
            weights_only=False,
        ).get("config") or {}
        trained_profile_mode = str(
            checkpoint_config.get("expert_profile_mode") or "node_conditioned"
        )
        if trained_profile_mode != args.expert_profile_mode:
            raise ValueError(
                f"{stage1_checkpoint} was trained with "
                f"expert_profile_mode={trained_profile_mode}, expected "
                f"{args.expert_profile_mode}"
            )
        stage1_model = load_stage1_model(
            stage1_checkpoint,
            stage1_dataset.input_dim,
            stage1_device,
        )
        assigner = ProjectedTaxonomyAssigner(
            TrainedTopMUnionEvaluator(stage1_dataset, stage1_model, stage1_device)
        )
    else:
        candidate_author_ids = sorted(
            {author_id for task in tasks for author_id in task.author_ids}
        )
        assigner = UntrainedTaxonomyAssigner(
            paths=paths,
            tasks=tasks,
            link_mode="minimal_tree",
            node_weight_mode=args.node_weight_mode,
            ancestor_resolver=MinimalTreeResolver(
                load_child_to_parents(Path(args.taxonomy_edges))
            ),
            include_root_node=False,
            root_queries=None,
            candidate_author_ids=candidate_author_ids,
            expert_profile_mode=args.expert_profile_mode,
        )

    per_task_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []
    raw_region_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []
    evaluated_edge_rows: list[dict[str, object]] = []
    for task_idx, task in enumerate(tasks, start=1):
        role_rows = role_rows_by_paper.get(task.paper_id, [])
        nodes, edges, row_by_node = tree_nodes_and_edges(task, role_rows)
        node_weights = {
            node_id: max(0.0, float(row_by_node.get(node_id, {}).get("node_weight", 1.0)))
            for node_id in nodes
        }
        paper_scores = predictions_by_paper.get(task.paper_id, {})
        rankings, valid_counts = node_rankings(task, assigner, args.candidate_top_m)
        candidate_pool = sorted({expert_id for ranking in rankings.values() for expert_id, _ in ranking})
        if args.assignment_aware:
            joint_candidate, joint_candidate_count = decode_assignment_aware(
                nodes=nodes,
                edges=edges,
                probabilities=paper_scores,
                rankings=rankings,
                candidate_pool=candidate_pool,
                node_weights=node_weights,
                eta=args.assignment_eta,
                beam_size=args.assignment_beam_size,
                extra_thresholds=args.assignment_extra_thresholds,
            )
            cut_pairs = set(joint_candidate.cut_pairs)
            regions = [list(region) for region in joint_candidate.regions]
            selected = list(joint_candidate.selected)
            objective = joint_candidate.assignment_score
            cut_log_likelihood = joint_candidate.cut_log_likelihood
            joint_score = joint_candidate.joint_score(args.assignment_eta)
            map_hamming_distance = joint_candidate.map_hamming_distance
        else:
            cut_pairs = (
                set(edges)
                if args.stage1_only
                else {edge for edge in edges if paper_scores.get(edge, 0.0) >= args.threshold}
            )
            regions = connected_components(nodes, edges, cut_pairs)
            all_region_scores = score_regions(regions, rankings, candidate_pool)
            selected = (
                select_independent_region_owners(all_region_scores)
                if args.owner_decoder == "independent"
                else assign_region_owners(all_region_scores)
            )
            objective = float(sum(score for _, _, score in selected))
            cut_log_likelihood = 0.0
            joint_score = objective
            map_hamming_distance = 0
            joint_candidate_count = 1
        owner_by_region = {
            region_idx: (expert_id, score)
            for region_idx, expert_id, score in selected
        }
        merged_owners = merge_owner_responsibilities(
            regions=regions,
            selected=selected,
        )
        assigned_ranking = [
            (
                owner.expert_id,
                owner.score,
                owner.source_region_indices[0],
            )
            for owner in merged_owners
        ]

        gold = set(task.author_ids)
        pred_raw = [expert_id for _, expert_id, _ in selected]
        pred_set = {owner.expert_id for owner in merged_owners}
        hits = len(gold & pred_set)
        precision = safe_div(hits, len(pred_set))
        recall = safe_div(hits, len(gold))
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        incomplete_regions = len(regions) - len(selected)
        task_row: dict[str, object] = {
                "paper_id": task.paper_id,
                "gold_team_size": len(gold),
                "pred_region_count": len(regions),
                "assigned_region_count": len(selected),
                "incomplete_region_count": incomplete_regions,
                "pred_size_raw": len(pred_raw),
                "pred_size_dedup": len(pred_set),
                "hits_dedup": hits,
                "raw_hits": sum(expert_id in gold for expert_id in pred_raw),
                "precision_dedup": f"{precision:.8g}",
                "recall_dedup": f"{recall:.8g}",
                "f1_dedup": f"{f1:.8g}",
                "candidate_pool_size": len(candidate_pool),
                "assignment_objective": f"{objective:.10g}",
                "cut_log_likelihood": f"{cut_log_likelihood:.10g}" if args.assignment_aware else "",
                "joint_score": f"{joint_score:.10g}" if args.assignment_aware else "",
                "map_hamming_distance": map_hamming_distance,
                "joint_candidate_count": joint_candidate_count,
                "gold_author_ids": ",".join(task.author_ids),
                "pred_author_ids_raw": ",".join(pred_raw),
                "pred_author_ids_dedup": ",".join(item[0] for item in assigned_ranking),
                "ranked_size": len(assigned_ranking),
                "ranked_author_ids": ",".join(item[0] for item in assigned_ranking),
            }
        for k in (2, 5, 10):
            top_ids = {item[0] for item in assigned_ranking[:k]}
            top_hits = len(top_ids & gold)
            top_precision = safe_div(top_hits, k)
            top_recall = safe_div(top_hits, len(gold))
            top_f1 = safe_div(2.0 * top_precision * top_recall, top_precision + top_recall)
            task_row.update(
                {
                    f"hits_at_{k}": top_hits,
                    f"precision_at_{k}": f"{top_precision:.8g}",
                    f"recall_at_{k}": f"{top_recall:.8g}",
                    f"f1_at_{k}": f"{top_f1:.8g}",
                }
            )
        per_task_rows.append(task_row)
        for rank, (expert_id, score, best_region) in enumerate(assigned_ranking, start=1):
            ranking_rows.append(
                {
                    "paper_id": task.paper_id,
                    "rank": rank,
                    "expert_id": expert_id,
                    "score": f"{score:.10g}",
                    "source": (
                        "independent_owner_merged"
                        if args.owner_decoder == "independent"
                        else "hungarian_owner"
                    ),
                    "best_region_idx": best_region,
                    "is_gold": int(expert_id in gold),
                }
            )
        for parent, child in edges:
            score = 1.0 if args.stage1_only else paper_scores.get((parent, child), 0.0)
            evaluated_edge_rows.append(
                {
                    "paper_id": task.paper_id,
                    "parent_node_id": parent,
                    "parent_node_name": row_by_node.get(parent, {}).get("node_name", parent),
                    "child_node_id": child,
                    "child_node_name": row_by_node.get(child, {}).get("node_name", child),
                    "pred_score": f"{score:.10g}",
                    "pred_cut": int((parent, child) in cut_pairs),
                }
            )
        for region_idx, region in enumerate(regions):
            assigned_author, region_score = owner_by_region.get(region_idx, ("", 0.0))
            raw_region_rows.append(
                {
                    "paper_id": task.paper_id,
                    "region_idx": region_idx,
                    "assigned_author_id": assigned_author,
                    "region_score": f"{region_score:.10g}",
                    "is_gold": int(assigned_author in gold),
                    "node_ids": ",".join(region),
                    "node_names": " | ".join(
                        str(row_by_node.get(node_id, {}).get("node_name", node_id))
                        for node_id in region
                    ),
                }
            )
        for assignment_idx, owner in enumerate(merged_owners):
            region_rows.append(
                {
                    "paper_id": task.paper_id,
                    "region_idx": assignment_idx,
                    "source_region_indices": ",".join(
                        str(value) for value in owner.source_region_indices
                    ),
                    "assigned_author_id": owner.expert_id,
                    "region_score": f"{owner.score:.10g}",
                    "is_gold": int(owner.expert_id in gold),
                    "node_ids": ",".join(owner.node_ids),
                    "node_names": " | ".join(
                        str(row_by_node.get(node_id, {}).get("node_name", node_id))
                        for node_id in owner.node_ids
                    ),
                }
            )
        if args.progress_every > 0 and (task_idx % args.progress_every == 0 or task_idx == len(tasks)):
            print(f"eval_progress tasks={task_idx}/{len(tasks)}", flush=True)

    summary = summarize(per_task_rows, args, assigner)
    write_tsv(out_dir / "metrics_summary.tsv", [summary])
    write_tsv(out_dir / "per_task_metrics.tsv", per_task_rows)
    write_tsv(out_dir / "region_assignments.tsv", region_rows)
    write_tsv(out_dir / "raw_region_assignments.tsv", raw_region_rows)
    write_tsv(out_dir / "expert_ranking.tsv", ranking_rows)
    write_tsv(out_dir / "edge_predictions.tsv", evaluated_edge_rows)
    with (out_dir / "native_size_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in per_task_rows:
            f.write(
                json.dumps(
                    {
                        "paper_id": row["paper_id"],
                        "ground_truth_author_ids": str(row["gold_author_ids"]).split(","),
                        "predictions": str(row["ranked_author_ids"]).split(",")
                        if row["ranked_author_ids"]
                        else [],
                        "predicted_team_size": int(row["pred_size_dedup"]),
                        "gold_team_size": int(row["gold_team_size"]),
                        "cut_threshold": args.threshold,
                        "owner_decoder": args.owner_decoder,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    run_config = {
        "model_dir": "" if args.stage1_only else str(model_dir),
        "checkpoint": "" if args.stage1_only else str(checkpoint),
        "stage1_checkpoint": (
            str(stage1_checkpoint) if args.score_space == "projected_cosine" else ""
        ),
        "score_space": args.score_space,
        "expert_profile_mode": args.expert_profile_mode,
        "trained_model_config": model_run_config,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "taxonomy_edges": args.taxonomy_edges,
        "threshold": args.threshold,
        "owner_decoder": args.owner_decoder,
        "assignment_aware": args.assignment_aware,
        "assignment_eta": args.assignment_eta,
        "assignment_beam_size": args.assignment_beam_size,
        "assignment_extra_thresholds": list(args.assignment_extra_thresholds),
        "candidate_top_m": args.candidate_top_m,
        "node_weight_mode": args.node_weight_mode,
        "region_score_mode": "sum",
        "ranking_source": (
            "independent per-region argmax, merged by expert and ranked by summed "
            "owned-region score; no completion"
            if args.owner_decoder == "independent"
            else "Hungarian-assigned region owners sorted by assigned region score; no completion"
        ),
        "max_papers": args.max_papers,
        "encoder": model_type,
        "decoder": (
            "all taxonomy nodes as singleton regions; Top-M union; Hungarian unique owner assignment"
            if args.stage1_only
            else (
                "k-best cut configurations; joint cut log-likelihood plus eta-weighted Hungarian assignment objective"
                if args.assignment_aware
                else (
                    "independent edge threshold; connected components; Top-M union; "
                    + (
                        "independent per-region owner argmax; repeated owners merged"
                        if args.owner_decoder == "independent"
                        else "Hungarian unique owner assignment"
                    )
                )
            )
        ),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
