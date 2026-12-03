#!/usr/bin/env python3
"""Derive auditable responsibility assignments for flat team baselines.

RarestFirst/KDD09 already serializes a required-skill-to-provider mapping.
For flat roster methods, this script applies the training-free frozen history
assignment (FHA) adapter described in the paper:

1. compare every non-root task-node role with every pre-task history document
   of each roster member under one frozen encoder;
2. average the member's top-m document similarities for each node;
3. maximize the node-weighted total score while assigning every task node to
   exactly one roster member and, whenever node_count >= roster_size, assigning
   at least one node to every member.

The exported objective and uniqueness fields refer to the unperturbed FHA
objective. Source order is used only as a deterministic tie break.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    canonical_tasks_jsonl: Path
    role_records_jsonl: Path
    role_ids_tsv: Path
    role_embeddings_npy: Path
    author_history_tsv: Path
    history_ids_tsv: Path
    history_embeddings_npy: Path


@dataclass(frozen=True)
class FlatPredictionSpec:
    dataset: str
    method: str
    source_path: Path
    roster_field: str
    variants: tuple[tuple[str, int | None], ...]
    filter_to_history_pool: bool = True


@dataclass(frozen=True)
class AssignmentSolution:
    owners: np.ndarray
    objective: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=ROOT / "results/baselines",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/baselines/assignments",
    )
    parser.add_argument("--top-m", type=int, default=3)
    parser.add_argument(
        "--uniqueness-atol",
        type=float,
        default=1e-9,
        help="Absolute tolerance for declaring two primary objectives tied.",
    )
    parser.add_argument(
        "--skip-uniqueness-check",
        action="store_true",
        help="Export deterministic assignments without resolving alternatives.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")


def read_first_tsv_column(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if not header:
            raise ValueError(f"Empty TSV header: {path}")
        return [str(row[0]) for row in reader if row]


def dedupe(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        item = str(value)
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def canonical_task_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for row in read_jsonl(path):
        paper_id = str(row.get("paper_id") or row.get("patent_id") or row.get("id"))
        if not paper_id:
            raise ValueError(f"Canonical task without ID in {path}")
        ids.append(paper_id)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate canonical task IDs in {path}")
    return ids


def load_role_records(
    role_records_jsonl: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_full_id: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(role_records_jsonl):
        full_id = str(row["id"])
        paper_id = str(row["paper_id"])
        if full_id in by_full_id:
            raise ValueError(f"Duplicate role ID in {role_records_jsonl}: {full_id}")
        by_full_id[full_id] = row
        if not bool(row.get("is_root")) and str(row.get("node_id")) != "__root__":
            by_paper[paper_id].append(row)
    return dict(by_paper), by_full_id


def load_author_history_indices(
    path: Path,
    history_id_to_index: Mapping[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    by_author: dict[str, list[int]] = defaultdict(list)
    raw_counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            author_id = str(row.get("author_id") or row.get("inventor_id") or "")
            paper_id = str(
                row.get("history_paper_id")
                or row.get("history_patent_id")
                or row.get("patent_id")
                or ""
            )
            if not author_id or not paper_id:
                continue
            raw_counts[author_id] += 1
            index = history_id_to_index.get(paper_id)
            if index is not None:
                by_author[author_id].append(index)
    deduped = {
        author_id: np.asarray(list(dict.fromkeys(indices)), dtype=np.int64)
        for author_id, indices in by_author.items()
        if indices
    }
    return deduped, dict(raw_counts)


def dataset_paths() -> dict[str, DatasetPaths]:
    dblp_root = (
        ROOT
        / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
    )
    dblp_roles = (
        ROOT
        / "outputs/dblp_role_descriptions_gptoss20b_grounded_ancestor_owned"
        / "test_2019_500_hist_ge5"
    )
    uspto_root = ROOT / "outputs/uspto_teamformationdata_test_2019"
    uspto_roles = (
        ROOT
        / "outputs/uspto_role_descriptions_gptoss20b_grounded_ancestor_owned"
        / "test_2019_500_hist_ge5"
    )
    return {
        "dblp": DatasetPaths(
            dataset="dblp",
            canonical_tasks_jsonl=dblp_root / "test_500.jsonl",
            role_records_jsonl=dblp_roles
            / "stage1_task_node_role_descriptions.jsonl",
            role_ids_tsv=dblp_roles / "role_description_embedding_ids.tsv",
            role_embeddings_npy=dblp_roles / "role_description_embeddings.npy",
            author_history_tsv=dblp_root
            / "test_history_embedding_inputs/author_history_papers.tsv",
            history_ids_tsv=dblp_root
            / "test_history_embeddings_openai/history_paper_embedding_ids.tsv",
            history_embeddings_npy=dblp_root
            / "test_history_embeddings_openai/history_paper_embeddings.npy",
        ),
        "uspto": DatasetPaths(
            dataset="uspto",
            canonical_tasks_jsonl=uspto_root / "test_500.jsonl",
            role_records_jsonl=uspto_roles
            / "stage1_task_node_role_descriptions.jsonl",
            role_ids_tsv=uspto_roles / "role_description_embedding_ids.tsv",
            role_embeddings_npy=uspto_roles / "role_description_embeddings.npy",
            author_history_tsv=uspto_root
            / "expert_history_inputs/author_history_papers.tsv",
            history_ids_tsv=uspto_root
            / "expert_history_inputs/history_paper_embedding_ids.tsv",
            history_embeddings_npy=uspto_root
            / "expert_history_inputs/history_paper_embeddings.npy",
        ),
    }


def prediction_specs(prediction_dir: Path) -> list[FlatPredictionSpec]:
    seq_root = ROOT / "cache/embed_soft_f1_seq2seq"
    return [
        FlatPredictionSpec(
            dataset="dblp",
            method="vBnn",
            source_path=prediction_dir / "CIKM22-1-predictions.jsonl",
            roster_field="predicted_author_ids",
            variants=(("native_stored100", None),),
        ),
        FlatPredictionSpec(
            dataset="uspto",
            method="vBnn",
            source_path=prediction_dir / "CIKM22-2-predictions.jsonl",
            roster_field="predicted_author_ids",
            variants=(("native_stored100", None),),
        ),
        FlatPredictionSpec(
            dataset="dblp",
            method="TNTRec",
            source_path=seq_root / "dblp/Seq2seq-1-predictions.jsonl",
            roster_field="predicted_author_ids",
            variants=(("native", None),),
        ),
        FlatPredictionSpec(
            dataset="uspto",
            method="TNTRec",
            source_path=seq_root / "uspto/Seq2seq-2-predictions.jsonl",
            roster_field="predicted_author_ids",
            variants=(("native", None),),
        ),
        FlatPredictionSpec(
            dataset="dblp",
            method="PTF",
            source_path=prediction_dir / "ASONAM25-1-predictions.jsonl",
            roster_field="predictions",
            variants=(("native_candidate_filtered", None),),
        ),
    ]


def prediction_paper_id(row: Mapping[str, Any]) -> str:
    return str(row.get("paper_id") or row.get("id") or "")


def load_prediction_map(
    path: Path,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        paper_id = prediction_paper_id(row)
        if not paper_id:
            raise ValueError(f"Prediction without task ID in {path}")
        if paper_id in output:
            raise ValueError(f"Duplicate task {paper_id} in {path}")
        output[paper_id] = row
    return output


def top_m_fha_score_matrix(
    role_matrix: np.ndarray,
    roster: Sequence[str],
    author_history_indices: Mapping[str, np.ndarray],
    history_embeddings: np.ndarray,
    top_m: int,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """Return node x expert FHA scores and top-evidence indices/scores."""
    if top_m < 1:
        raise ValueError("top_m must be positive")
    histories = [author_history_indices[expert_id] for expert_id in roster]
    offsets = np.cumsum([0] + [len(indices) for indices in histories])
    concatenated = np.concatenate(histories)
    all_similarities = np.asarray(
        role_matrix @ history_embeddings[concatenated].T,
        dtype=np.float64,
    )
    node_count = role_matrix.shape[0]
    scores = np.empty((node_count, len(roster)), dtype=np.float64)
    evidence: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for expert_index, indices in enumerate(histories):
        start = int(offsets[expert_index])
        end = int(offsets[expert_index + 1])
        block = all_similarities[:, start:end]
        retained = min(top_m, block.shape[1])
        for node_index in range(node_count):
            row = block[node_index]
            if retained == len(row):
                local = np.arange(len(row), dtype=np.int64)
            else:
                local = np.argpartition(row, -retained)[-retained:]
            local = local[np.argsort(-row[local], kind="stable")]
            selected_scores = row[local]
            scores[node_index, expert_index] = float(np.mean(selected_scores))
            evidence[(node_index, expert_index)] = (
                indices[local],
                np.asarray(selected_scores, dtype=np.float64),
            )
    return scores, evidence


def solve_primary_assignment(
    weighted_scores: np.ndarray,
    forbidden_edge: tuple[int, int] | None = None,
) -> AssignmentSolution | None:
    """Solve the all-node, all-member-when-feasible FHA objective exactly."""
    node_count, expert_count = weighted_scores.shape
    if node_count == 0 or expert_count == 0:
        return None
    allowed = np.array(weighted_scores, dtype=np.float64, copy=True)
    if forbidden_edge is not None:
        allowed[forbidden_edge] = -np.inf
    if np.any(np.all(~np.isfinite(allowed), axis=1)):
        return None

    baseline_owner = np.argmax(allowed, axis=1)
    baseline_score = allowed[np.arange(node_count), baseline_owner]
    if node_count < expert_count:
        return AssignmentSolution(
            owners=baseline_owner.astype(np.int64),
            objective=float(np.sum(baseline_score)),
        )

    delta = allowed - baseline_score[:, None]
    finite_delta = np.where(np.isfinite(delta), delta, -1e100)
    expert_rows, selected_nodes = linear_sum_assignment(
        finite_delta.T,
        maximize=True,
    )
    if len(expert_rows) != expert_count:
        return None
    if np.any(finite_delta.T[expert_rows, selected_nodes] <= -1e90):
        return None
    owners = baseline_owner.astype(np.int64)
    for expert_index, node_index in zip(expert_rows, selected_nodes):
        owners[int(node_index)] = int(expert_index)
    objective = float(np.sum(allowed[np.arange(node_count), owners]))
    return AssignmentSolution(owners=owners, objective=objective)


def assignment_uniqueness(
    weighted_scores: np.ndarray,
    solution: AssignmentSolution,
    atol: float,
) -> tuple[bool, float | None, float | None]:
    """Resolve the best solution that differs on at least one chosen edge."""
    best_alternative = -math.inf
    for node_index, expert_index in enumerate(solution.owners.tolist()):
        alternative = solve_primary_assignment(
            weighted_scores,
            forbidden_edge=(node_index, expert_index),
        )
        if alternative is not None:
            best_alternative = max(best_alternative, alternative.objective)
    if not math.isfinite(best_alternative):
        return True, None, None
    tolerance = max(atol, atol * max(1.0, abs(solution.objective)))
    gap = float(solution.objective - best_alternative)
    return gap > tolerance, float(best_alternative), gap


def make_fha_row(
    *,
    dataset: str,
    method: str,
    roster_variant: str,
    paper_id: str,
    source_path: Path,
    source_roster: list[str],
    roster: list[str],
    filtered_out: list[str],
    role_records: list[dict[str, Any]],
    role_id_to_index: Mapping[str, int],
    role_embeddings: np.ndarray,
    author_history_indices: Mapping[str, np.ndarray],
    history_ids: Sequence[str],
    history_embeddings: np.ndarray,
    top_m: int,
    uniqueness_atol: float,
    check_uniqueness: bool,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "paper_id": paper_id,
        "dataset": dataset,
        "method": method,
        "roster_variant": roster_variant,
        "assignment_source": "posthoc_frozen_history_assignment",
        "assignment_unit": "non_root_task_node",
        "source_prediction_file": str(source_path),
        "source_predicted_expert_ids": source_roster,
        "predicted_team_ids": roster,
        "candidate_filter_removed_expert_ids": filtered_out,
        "team_size": len(roster),
        "node_count": len(role_records),
        "top_m_history_documents": top_m,
        "encoder": "OpenAI text-embedding-3-small (frozen, normalized)",
        "objective": (
            "maximize sum(node_weight * mean_top_m_history_cosine) with every "
            "node assigned once and every member used whenever node_count >= team_size"
        ),
        "tie_break": (
            "deterministic source roster order and task-node record order; "
            "tie break does not change the reported primary objective"
        ),
    }
    if not role_records:
        return {
            **base,
            "status": "missing_task_nodes",
            "node_assignments": [],
            "expert_assignments": [],
        }
    if not roster:
        return {
            **base,
            "status": "empty_roster",
            "all_members_assigned_constraint_feasible": False,
            "all_members_assigned": False,
            "unassigned_node_ids": [str(row["node_id"]) for row in role_records],
            "node_assignments": [],
            "expert_assignments": [],
        }
    missing_history = [
        expert_id for expert_id in roster if expert_id not in author_history_indices
    ]
    if missing_history:
        return {
            **base,
            "status": "missing_history",
            "missing_history_expert_ids": missing_history,
            "node_assignments": [],
            "expert_assignments": [],
        }

    role_indices = np.asarray(
        [role_id_to_index[str(row["id"])] for row in role_records],
        dtype=np.int64,
    )
    role_matrix = np.asarray(role_embeddings[role_indices], dtype=np.float32)
    weights = np.asarray(
        [float(row.get("node_weight") or 1.0) for row in role_records],
        dtype=np.float64,
    )
    scores, evidence = top_m_fha_score_matrix(
        role_matrix,
        roster,
        author_history_indices,
        history_embeddings,
        top_m,
    )
    weighted_scores = scores * weights[:, None]
    solution = solve_primary_assignment(weighted_scores)
    if solution is None:
        return {
            **base,
            "status": "assignment_infeasible",
            "node_assignments": [],
            "expert_assignments": [],
        }

    if check_uniqueness:
        is_unique, alternative_objective, objective_gap = assignment_uniqueness(
            weighted_scores,
            solution,
            uniqueness_atol,
        )
    else:
        is_unique, alternative_objective, objective_gap = None, None, None

    nodes_by_expert: dict[str, list[dict[str, Any]]] = {
        expert_id: [] for expert_id in roster
    }
    node_assignments: list[dict[str, Any]] = []
    for node_index, expert_index in enumerate(solution.owners.tolist()):
        role = role_records[node_index]
        expert_id = roster[expert_index]
        top_indices, top_scores = evidence[(node_index, expert_index)]
        item = {
            "node_id": str(role["node_id"]),
            "node_name": str(role.get("node_name") or ""),
            "node_level": role.get("node_level"),
            "node_weight": float(weights[node_index]),
            "owner_id": expert_id,
            "fha_score": float(scores[node_index, expert_index]),
            "weighted_objective_contribution": float(
                weighted_scores[node_index, expert_index]
            ),
            "top_history_evidence": [
                {
                    "history_document_id": history_ids[int(history_index)],
                    "cosine_similarity": float(similarity),
                }
                for history_index, similarity in zip(
                    top_indices.tolist(),
                    top_scores.tolist(),
                )
            ],
        }
        node_assignments.append(item)
        nodes_by_expert[expert_id].append(item)

    expert_assignments = []
    for expert_id in roster:
        assigned = nodes_by_expert[expert_id]
        expert_assignments.append(
            {
                "expert_id": expert_id,
                "node_ids": [row["node_id"] for row in assigned],
                "node_names": [row["node_name"] for row in assigned],
                "assigned_node_count": len(assigned),
                "assigned_weight": float(
                    sum(float(row["node_weight"]) for row in assigned)
                ),
            }
        )
    zero_load = [
        row["expert_id"]
        for row in expert_assignments
        if int(row["assigned_node_count"]) == 0
    ]
    feasible = len(role_records) >= len(roster)
    return {
        **base,
        "status": "success",
        "all_members_assigned_constraint_feasible": feasible,
        "all_members_assigned": not zero_load,
        "zero_load_expert_ids": zero_load,
        "primary_objective": solution.objective,
        "primary_optimum_is_unique": is_unique,
        "best_distinct_assignment_objective": alternative_objective,
        "objective_gap_to_best_distinct_assignment": objective_gap,
        "uniqueness_tolerance": uniqueness_atol if check_uniqueness else None,
        "node_assignments": node_assignments,
        "expert_assignments": expert_assignments,
    }


def export_flat_assignments(
    spec: FlatPredictionSpec,
    paths: DatasetPaths,
    output_dir: Path,
    top_m: int,
    uniqueness_atol: float,
    check_uniqueness: bool,
) -> list[dict[str, Any]]:
    prediction_map = load_prediction_map(spec.source_path)
    task_ids = canonical_task_ids(paths.canonical_tasks_jsonl)
    role_records_by_paper, _ = load_role_records(paths.role_records_jsonl)
    role_ids = read_first_tsv_column(paths.role_ids_tsv)
    role_id_to_index = {role_id: index for index, role_id in enumerate(role_ids)}
    role_embeddings = np.load(paths.role_embeddings_npy, mmap_mode="r")
    if len(role_ids) != role_embeddings.shape[0]:
        raise ValueError(f"Role ID/vector row mismatch for {spec.dataset}")

    history_ids = read_first_tsv_column(paths.history_ids_tsv)
    history_id_to_index = {
        history_id: index for index, history_id in enumerate(history_ids)
    }
    history_embeddings = np.load(paths.history_embeddings_npy, mmap_mode="r")
    if len(history_ids) != history_embeddings.shape[0]:
        raise ValueError(f"History ID/vector row mismatch for {spec.dataset}")
    if role_embeddings.shape[1] != history_embeddings.shape[1]:
        raise ValueError(f"Incompatible role/history embedding dimensions")
    author_history_indices, raw_history_counts = load_author_history_indices(
        paths.author_history_tsv,
        history_id_to_index,
    )
    history_pool = set(author_history_indices)

    summaries: list[dict[str, Any]] = []
    for variant_name, cutoff in spec.variants:
        output_rows: list[dict[str, Any]] = []
        for paper_id in task_ids:
            source = prediction_map.get(paper_id)
            if source is None:
                output_rows.append(
                    {
                        "paper_id": paper_id,
                        "dataset": spec.dataset,
                        "method": spec.method,
                        "roster_variant": variant_name,
                        "assignment_source": "posthoc_frozen_history_assignment",
                        "assignment_unit": "non_root_task_node",
                        "source_prediction_file": str(spec.source_path),
                        "status": "missing_prediction",
                        "source_predicted_expert_ids": [],
                        "predicted_team_ids": [],
                        "candidate_filter_removed_expert_ids": [],
                        "team_size": 0,
                        "node_count": len(role_records_by_paper.get(paper_id, [])),
                        "node_assignments": [],
                        "expert_assignments": [],
                    }
                )
                continue
            full_ranking = dedupe(source.get(spec.roster_field) or [])
            source_roster = (
                full_ranking if cutoff is None else full_ranking[: int(cutoff)]
            )
            if spec.filter_to_history_pool:
                roster = [
                    expert_id
                    for expert_id in source_roster
                    if expert_id in history_pool
                ]
                filtered_out = [
                    expert_id
                    for expert_id in source_roster
                    if expert_id not in history_pool
                ]
            else:
                roster = list(source_roster)
                filtered_out = []
            row = make_fha_row(
                dataset=spec.dataset,
                method=spec.method,
                roster_variant=variant_name,
                paper_id=paper_id,
                source_path=spec.source_path,
                source_roster=source_roster,
                roster=roster,
                filtered_out=filtered_out,
                role_records=role_records_by_paper.get(paper_id, []),
                role_id_to_index=role_id_to_index,
                role_embeddings=role_embeddings,
                author_history_indices=author_history_indices,
                history_ids=history_ids,
                history_embeddings=history_embeddings,
                top_m=top_m,
                uniqueness_atol=uniqueness_atol,
                check_uniqueness=check_uniqueness,
            )
            row["history_document_count_by_expert"] = {
                expert_id: int(
                    len(author_history_indices.get(expert_id, np.empty(0)))
                )
                for expert_id in roster
            }
            row["raw_history_membership_count_by_expert"] = {
                expert_id: int(raw_history_counts.get(expert_id, 0))
                for expert_id in roster
            }
            output_rows.append(row)

        filename = (
            f"{spec.method}-{spec.dataset}-{variant_name}-fha-m{top_m}-assignments.jsonl"
        )
        output_path = output_dir / filename
        write_jsonl(output_path, output_rows)
        status_counts = Counter(str(row["status"]) for row in output_rows)
        success_rows = [row for row in output_rows if row["status"] == "success"]
        unique_counts = Counter(
            str(row.get("primary_optimum_is_unique")) for row in success_rows
        )
        summaries.append(
            {
                "dataset": spec.dataset,
                "method": spec.method,
                "variant": variant_name,
                "assignment_source": "posthoc_frozen_history_assignment",
                "output_file": str(output_path),
                "rows": len(output_rows),
                "status_counts": dict(sorted(status_counts.items())),
                "source_prediction_rows": len(prediction_map),
                "source_roster_occurrences": sum(
                    len(row.get("source_predicted_expert_ids") or [])
                    for row in output_rows
                ),
                "retained_roster_occurrences": sum(
                    len(row.get("predicted_team_ids") or []) for row in output_rows
                ),
                "candidate_filter_removed_occurrences": sum(
                    len(row.get("candidate_filter_removed_expert_ids") or [])
                    for row in output_rows
                ),
                "unique_optimum_counts_on_success": dict(sorted(unique_counts.items())),
                "zero_load_member_occurrences_on_success": sum(
                    len(row.get("zero_load_expert_ids") or []) for row in success_rows
                ),
            }
        )
    return summaries


def export_kdd_implicit(
    source_path: Path,
    dataset: str,
    output_dir: Path,
) -> dict[str, Any]:
    rows = [
        row
        for row in read_jsonl(source_path)
        if str(row.get("graph_setting")) == "large_weight"
    ]
    output_rows = []
    for row in rows:
        skill_to_provider = {
            str(skill): str(provider)
            for skill, provider in (row.get("skill_to_provider") or {}).items()
        }
        target_skills = [str(skill) for skill in row.get("target_skills") or []]
        predicted_team = dedupe(row.get("assigned_provider_ids") or [])
        connected_team = dedupe(row.get("full_team_ids") or [])
        functional_providers = dedupe(row.get("functional_provider_ids") or [])
        connector_only = [
            expert_id
            for expert_id in connected_team
            if expert_id not in set(predicted_team)
        ]
        assignments = [
            {
                "skill": skill,
                "owner_id": skill_to_provider.get(skill),
                "selected_path": [
                    str(value)
                    for value in (row.get("selected_paths") or {}).get(skill, [])
                ],
            }
            for skill in target_skills
        ]
        by_expert: dict[str, list[str]] = {expert_id: [] for expert_id in predicted_team}
        for skill, provider in skill_to_provider.items():
            by_expert.setdefault(provider, []).append(skill)
        output_rows.append(
            {
                "paper_id": str(row["paper_id"]),
                "dataset": dataset,
                "method": "RarestFirst",
                "source_prediction_file": str(source_path),
                "source_graph_setting": "large_weight",
                "assignment_source": "method_native_implicit",
                "assignment_unit": "required_skill",
                "status": str(row.get("status") or ""),
                "target_skills": target_skills,
                "predicted_team_ids": predicted_team,
                "connected_team_ids": connected_team,
                "functional_provider_ids": functional_providers,
                "connected_team_non_roster_ids": connector_only,
                "skill_assignments": assignments,
                "expert_assignments": [
                    {
                        "expert_id": expert_id,
                        "skills": by_expert.get(expert_id, []),
                        "responsibility_type": (
                            "functional_provider"
                            if by_expert.get(expert_id)
                            else "connector_only"
                        ),
                    }
                    for expert_id in predicted_team
                ],
                "all_required_skills_assigned": all(
                    skill_to_provider.get(skill) for skill in target_skills
                ),
                "serialized_mapping_is_single_valued": True,
                "optimizer_primary_optimum_is_unique": None,
                "optimizer_uniqueness_note": (
                    "The file contains one selected provider per skill, but lacks "
                    "the full alternative support/objective state needed to prove "
                    "that the underlying optimization optimum is mathematically unique."
                ),
            }
        )
    if len(output_rows) != 500:
        raise ValueError(
            f"Expected 500 large_weight rows in {source_path}, got {len(output_rows)}"
        )
    output_path = output_dir / f"RarestFirst-{dataset}-large_weight-implicit-assignments.jsonl"
    write_jsonl(output_path, output_rows)
    return {
        "dataset": dataset,
        "method": "RarestFirst",
        "variant": "large_weight",
        "assignment_source": "method_native_implicit",
        "output_file": str(output_path),
        "rows": len(output_rows),
        "status_counts": dict(
            sorted(Counter(str(row["status"]) for row in output_rows).items())
        ),
        "all_required_skills_assigned_rows": sum(
            bool(row["all_required_skills_assigned"]) for row in output_rows
        ),
        "connected_team_non_roster_occurrences": sum(
            len(row["connected_team_non_roster_ids"]) for row in output_rows
        ),
    }


def load_gold_teams(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    teams: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        paper_id = str(row.get("paper_id") or row.get("patent_id") or row.get("id"))
        order.append(paper_id)
        teams[paper_id] = dedupe(
            row.get("team_author_ids")
            or row.get("team_inventor_ids")
            or row.get("true_team")
            or []
        )
    return order, teams


def exact_roster_metrics(
    order: Sequence[str],
    gold: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Sequence[str]],
) -> dict[str, float | int]:
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    predicted_occurrences = 0
    gold_occurrences = 0
    true_positive_occurrences = 0
    empty_rosters = 0
    for paper_id in order:
        predicted = set(map(str, predictions.get(paper_id, [])))
        target = set(map(str, gold[paper_id]))
        true_positive = len(predicted & target)
        precision = true_positive / len(predicted) if predicted else 0.0
        recall = true_positive / len(target) if target else 0.0
        f1 = (
            2.0 * true_positive / (len(predicted) + len(target))
            if predicted or target
            else 1.0
        )
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1
        predicted_occurrences += len(predicted)
        gold_occurrences += len(target)
        true_positive_occurrences += true_positive
        empty_rosters += not predicted
    task_count = len(order)
    return {
        "tasks": task_count,
        "mean_team_size": predicted_occurrences / task_count,
        "empty_rosters": empty_rosters,
        "macro_exact_precision_percent": 100.0 * macro_precision / task_count,
        "macro_exact_recall_percent": 100.0 * macro_recall / task_count,
        "macro_exact_f1_percent": 100.0 * macro_f1 / task_count,
        "micro_exact_f1_percent": (
            100.0
            * 2.0
            * true_positive_occurrences
            / (predicted_occurrences + gold_occurrences)
            if predicted_occurrences + gold_occurrences
            else 0.0
        ),
    }


def source_native_rosters(
    *,
    source_path: Path,
    roster_field: str,
    candidate_pool: set[str],
    graph_setting: str | None = None,
) -> tuple[
    dict[str, list[str]],
    dict[str, list[str]],
    int,
]:
    raw: dict[str, list[str]] = {}
    filtered: dict[str, list[str]] = {}
    removed_occurrences = 0
    for row in read_jsonl(source_path):
        if graph_setting is not None and str(row.get("graph_setting")) != graph_setting:
            continue
        paper_id = prediction_paper_id(row)
        roster = dedupe(row.get(roster_field) or [])
        retained = [expert_id for expert_id in roster if expert_id in candidate_pool]
        raw[paper_id] = roster
        filtered[paper_id] = retained
        removed_occurrences += len(roster) - len(retained)
    return raw, filtered, removed_occurrences


def assignment_rosters(path: Path) -> dict[str, list[str]]:
    return {
        str(row["paper_id"]): dedupe(row.get("predicted_team_ids") or [])
        for row in read_jsonl(path)
    }


def write_native_roster_fidelity_report(
    prediction_dir: Path,
    output_dir: Path,
    paths_by_dataset: Mapping[str, DatasetPaths],
    top_m: int,
) -> list[dict[str, Any]]:
    seq_root = ROOT / "cache/embed_soft_f1_seq2seq"
    cases = [
        {
            "dataset": "dblp",
            "method": "RarestFirst",
            "source": prediction_dir / "KDD09-1-predictions.jsonl",
            "roster_field": "assigned_provider_ids",
            "graph_setting": "large_weight",
            "assignment": output_dir
            / "RarestFirst-dblp-large_weight-implicit-assignments.jsonl",
        },
        {
            "dataset": "uspto",
            "method": "RarestFirst",
            "source": prediction_dir / "KDD09-2-predictions.jsonl",
            "roster_field": "assigned_provider_ids",
            "graph_setting": "large_weight",
            "assignment": output_dir
            / "RarestFirst-uspto-large_weight-implicit-assignments.jsonl",
        },
        {
            "dataset": "dblp",
            "method": "vBnn",
            "source": prediction_dir / "CIKM22-1-predictions.jsonl",
            "roster_field": "predicted_author_ids",
            "graph_setting": None,
            "assignment": output_dir
            / f"vBnn-dblp-native_stored100-fha-m{top_m}-assignments.jsonl",
        },
        {
            "dataset": "uspto",
            "method": "vBnn",
            "source": prediction_dir / "CIKM22-2-predictions.jsonl",
            "roster_field": "predicted_author_ids",
            "graph_setting": None,
            "assignment": output_dir
            / f"vBnn-uspto-native_stored100-fha-m{top_m}-assignments.jsonl",
        },
        {
            "dataset": "dblp",
            "method": "TNTRec",
            "source": seq_root / "dblp/Seq2seq-1-predictions.jsonl",
            "roster_field": "predicted_author_ids",
            "graph_setting": None,
            "assignment": output_dir
            / f"TNTRec-dblp-native-fha-m{top_m}-assignments.jsonl",
        },
        {
            "dataset": "uspto",
            "method": "TNTRec",
            "source": seq_root / "uspto/Seq2seq-2-predictions.jsonl",
            "roster_field": "predicted_author_ids",
            "graph_setting": None,
            "assignment": output_dir
            / f"TNTRec-uspto-native-fha-m{top_m}-assignments.jsonl",
        },
        {
            "dataset": "dblp",
            "method": "PTF",
            "source": prediction_dir / "ASONAM25-1-predictions.jsonl",
            "roster_field": "predictions",
            "graph_setting": None,
            "assignment": output_dir
            / f"PTF-dblp-native_candidate_filtered-fha-m{top_m}-assignments.jsonl",
        },
    ]
    report: list[dict[str, Any]] = []
    for case in cases:
        dataset = str(case["dataset"])
        order, gold = load_gold_teams(
            paths_by_dataset[dataset].canonical_tasks_jsonl
        )
        candidate_pool = {
            expert_id for team in gold.values() for expert_id in team
        }
        raw, filtered, removed = source_native_rosters(
            source_path=Path(case["source"]),
            roster_field=str(case["roster_field"]),
            candidate_pool=candidate_pool,
            graph_setting=(
                str(case["graph_setting"])
                if case["graph_setting"] is not None
                else None
            ),
        )
        assigned = assignment_rosters(Path(case["assignment"]))
        mismatched_tasks = [
            paper_id
            for paper_id in order
            if set(filtered.get(paper_id, [])) != set(assigned.get(paper_id, []))
        ]
        source_metrics = exact_roster_metrics(order, gold, filtered)
        assignment_metrics = exact_roster_metrics(order, gold, assigned)
        report.append(
            {
                "dataset": dataset,
                "method": case["method"],
                "source_prediction_file": str(case["source"]),
                "source_roster_field": case["roster_field"],
                "source_prediction_tasks": len(raw),
                "candidate_pool_size": len(candidate_pool),
                "candidate_filter_removed_occurrences": removed,
                "assignment_file": str(case["assignment"]),
                "roster_mismatch_tasks": len(mismatched_tasks),
                "roster_mismatch_task_ids": mismatched_tasks,
                "source_candidate_filtered_metrics": source_metrics,
                "assignment_output_metrics": assignment_metrics,
                "macro_exact_f1_delta_percent": float(
                    assignment_metrics["macro_exact_f1_percent"]
                    - source_metrics["macro_exact_f1_percent"]
                ),
            }
        )

    report_path = output_dir / "native_roster_fidelity.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tsv_path = output_dir / "native_roster_fidelity.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "dataset",
            "method",
            "source_prediction_tasks",
            "candidate_pool_size",
            "candidate_filter_removed_occurrences",
            "roster_mismatch_tasks",
            "mean_team_size",
            "empty_rosters",
            "source_macro_exact_precision_percent",
            "source_macro_exact_recall_percent",
            "source_macro_exact_f1_percent",
            "assignment_macro_exact_f1_percent",
            "macro_exact_f1_delta_percent",
        ]
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        for row in report:
            source_metrics = row["source_candidate_filtered_metrics"]
            assignment_metrics = row["assignment_output_metrics"]
            writer.writerow(
                {
                    "dataset": row["dataset"],
                    "method": row["method"],
                    "source_prediction_tasks": row["source_prediction_tasks"],
                    "candidate_pool_size": row["candidate_pool_size"],
                    "candidate_filter_removed_occurrences": row[
                        "candidate_filter_removed_occurrences"
                    ],
                    "roster_mismatch_tasks": row["roster_mismatch_tasks"],
                    "mean_team_size": source_metrics["mean_team_size"],
                    "empty_rosters": source_metrics["empty_rosters"],
                    "source_macro_exact_precision_percent": source_metrics[
                        "macro_exact_precision_percent"
                    ],
                    "source_macro_exact_recall_percent": source_metrics[
                        "macro_exact_recall_percent"
                    ],
                    "source_macro_exact_f1_percent": source_metrics[
                        "macro_exact_f1_percent"
                    ],
                    "assignment_macro_exact_f1_percent": assignment_metrics[
                        "macro_exact_f1_percent"
                    ],
                    "macro_exact_f1_delta_percent": row[
                        "macro_exact_f1_delta_percent"
                    ],
                }
            )
    return report


def remove_non_native_legacy_outputs(output_dir: Path) -> list[str]:
    removed: list[str] = []
    for path in sorted(output_dir.glob("vBnn-*-at*-fha-m*-assignments.jsonl")):
        path.unlink()
        removed.append(str(path))
    return removed


def main() -> None:
    args = parse_args()
    if args.top_m < 1:
        raise SystemExit("--top-m must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    removed_non_native_outputs = remove_non_native_legacy_outputs(args.output_dir)

    summaries: list[dict[str, Any]] = []
    summaries.append(
        export_kdd_implicit(
            args.prediction_dir / "KDD09-1-predictions.jsonl",
            "dblp",
            args.output_dir,
        )
    )
    summaries.append(
        export_kdd_implicit(
            args.prediction_dir / "KDD09-2-predictions.jsonl",
            "uspto",
            args.output_dir,
        )
    )
    paths_by_dataset = dataset_paths()
    for spec in prediction_specs(args.prediction_dir):
        summaries.extend(
            export_flat_assignments(
                spec,
                paths_by_dataset[spec.dataset],
                args.output_dir,
                args.top_m,
                args.uniqueness_atol,
                not args.skip_uniqueness_check,
            )
        )
    roster_fidelity = write_native_roster_fidelity_report(
        args.prediction_dir,
        args.output_dir,
        paths_by_dataset,
        args.top_m,
    )
    if any(int(row["roster_mismatch_tasks"]) for row in roster_fidelity):
        raise RuntimeError("Assignment changed at least one candidate-filtered roster")
    if any(
        abs(float(row["macro_exact_f1_delta_percent"])) > 1e-12
        for row in roster_fidelity
    ):
        raise RuntimeError("Assignment changed candidate-filtered Native-Size Exact F1")

    manifest = {
        "protocol": {
            "scope": (
                "Candidate-pool-constrained Native-Size rosters only. Responsibility "
                "assignment must not add, remove, or replace roster members."
            ),
            "kdd": (
                "Keep only graph_setting=large_weight. The Native-Size roster is "
                "assigned_provider_ids, which reproduces the originally reported KDD "
                "precision/recall/F1. full_team_ids is retained only as connected-team "
                "audit metadata and does not count toward team size."
            ),
            "flat_methods": (
                f"Frozen history assignment over all non-root task nodes; mean top-{args.top_m} "
                "role/history-document cosine; node-weighted maximum objective; "
                "every node exactly one owner; every member at least one node "
                "whenever feasible."
            ),
            "vbnn_policy": (
                "By the experiment's declared Native-Size protocol, every one of the "
                "100 experts stored in each vBnn prediction row is the output roster. "
                "No score threshold or @K truncation is applied. Because the roster is "
                "usually larger than the non-root task-node set, zero-responsibility "
                "members are retained rather than changing the roster."
            ),
            "ptf_policy": (
                "PTF native predictions are filtered to the canonical temporally "
                "eligible history pool before FHA; missing task rows remain explicit."
            ),
            "excluded_source": (
                "TOIS23-predictions.jsonl is intentionally excluded because VAE-TF "
                "was removed from the requested baseline set."
            ),
            "top_m": args.top_m,
            "uniqueness_atol": args.uniqueness_atol,
            "uniqueness_checked": not args.skip_uniqueness_check,
        },
        "outputs": summaries,
        "native_roster_fidelity": roster_fidelity,
        "removed_superseded_non_native_outputs": removed_non_native_outputs,
    }
    manifest_path = args.output_dir / "assignment_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
