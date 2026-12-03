"""Frozen-embedding hard-negative mining for Stage-1 training."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np

from src.stage1_smoke_training import (
    Stage1LossComputer,
    Stage1Task,
    deterministic_global_negative_sample,
)


def balanced_round_robin_unique(
    ranked_lists: Sequence[Sequence[str]],
    *,
    excluded: Sequence[str] = (),
    limit: int,
) -> list[str]:
    """Take unique candidates rank-by-rank across task-node rankings."""
    if limit <= 0:
        return []
    seen = {str(author_id) for author_id in excluded}
    selected: list[str] = []
    max_length = max((len(values) for values in ranked_lists), default=0)
    for rank in range(max_length):
        for values in ranked_lists:
            if rank >= len(values):
                continue
            author_id = str(values[rank])
            if author_id in seen:
                continue
            seen.add(author_id)
            selected.append(author_id)
            if len(selected) >= limit:
                return selected
    return selected


def compose_hardmix_negative_sample(
    author_pool: Sequence[str],
    gold_author_ids: Sequence[str],
    ranked_hard_author_ids: Sequence[str],
    *,
    total_size: int,
    hard_count: int,
    seed: int,
    sample_round: int,
    paper_id: str,
) -> tuple[list[str], list[int]]:
    """Compose fixed-budget hard/uniform negatives without duplicates."""
    if total_size <= 0:
        return [], []
    gold = {str(author_id) for author_id in gold_author_ids}
    pool = {str(author_id) for author_id in author_pool}
    selected_hard: list[str] = []
    seen = set(gold)
    for author_id_raw in ranked_hard_author_ids:
        author_id = str(author_id_raw)
        if author_id not in pool or author_id in seen:
            continue
        seen.add(author_id)
        selected_hard.append(author_id)
        if len(selected_hard) >= min(int(hard_count), int(total_size)):
            break

    uniform_count = int(total_size) - len(selected_hard)
    selected_uniform = deterministic_global_negative_sample(
        author_pool,
        [*gold, *selected_hard],
        uniform_count,
        seed=seed,
        sample_round=sample_round,
        paper_id=paper_id,
    )
    selected = [*selected_hard, *selected_uniform]
    if len(selected) != int(total_size):
        raise ValueError(
            f"paper {paper_id} round {sample_round} produced {len(selected)} "
            f"negatives, expected {total_size}"
        )
    if len(set(selected)) != len(selected):
        raise ValueError(
            f"paper {paper_id} round {sample_round} produced duplicate negatives"
        )
    if set(selected) & gold:
        raise ValueError(
            f"paper {paper_id} round {sample_round} includes a gold author"
        )
    sources = [1] * len(selected_hard) + [0] * len(selected_uniform)
    return selected, sources


def mine_balanced_untrained_hard_negatives(
    loss_computer: Stage1LossComputer,
    tasks: Sequence[Stage1Task],
    *,
    per_node_top_m: int,
    hard_count: int,
    query_chunk_size: int = 256,
    progress: Callable[[str], None] | None = None,
) -> dict[str, list[str]]:
    """Mine raw-cosine candidates and balance them across task nodes."""
    if per_node_top_m <= 0 or hard_count <= 0:
        return {task.paper_id: [] for task in tasks}
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive")

    node_items: dict[str, list[tuple[str, int, str, set[str]]]] = defaultdict(list)
    rankings_by_paper: dict[str, list[list[str]]] = {
        task.paper_id: [[] for _ in task.node_ids]
        for task in tasks
    }
    task_gold_sizes: dict[str, int] = {}
    for task in tasks:
        gold = {str(author_id) for author_id in task.author_ids}
        task_gold_sizes[task.paper_id] = len(gold)
        for node_position, (role_id, node_id) in enumerate(
            zip(task.role_record_ids, task.node_ids)
        ):
            node_items[str(node_id)].append(
                (task.paper_id, node_position, role_id, gold)
            )

    relevant_node_ids = set(node_items)
    supporting_authors_by_node: dict[str, list[str]] = defaultdict(list)
    for author_id in loss_computer.dataset.author_ids:
        node_weights = loss_computer.dataset.author_node_history_weights.get(
            str(author_id),
            {},
        )
        for node_id, weighted_indices in node_weights.items():
            node_id = str(node_id)
            if node_id in relevant_node_ids and weighted_indices:
                supporting_authors_by_node[node_id].append(str(author_id))

    total_nodes = len(node_items)
    for node_number, (node_id, items) in enumerate(node_items.items(), start=1):
        author_ids: list[str] = []
        expert_vectors: list[np.ndarray] = []
        for author_id in supporting_authors_by_node.get(node_id, []):
            weighted_indices = (
                loss_computer.dataset.author_node_history_weights[author_id][node_id]
            )
            history_indices = [index for index, _ in weighted_indices]
            weights = np.asarray(
                [weight for _, weight in weighted_indices],
                dtype=np.float32,
            )
            weight_sum = float(weights.sum())
            if weight_sum <= loss_computer.config.alpha_eps:
                continue
            raw = (
                loss_computer.dataset.history_embeddings[history_indices]
                * weights[:, None]
            ).sum(axis=0) / weight_sum
            norm = float(np.linalg.norm(raw))
            if norm <= 1e-12:
                continue
            author_ids.append(author_id)
            expert_vectors.append(
                (raw / norm).astype(np.float32, copy=False)
            )
        if expert_vectors:
            expert_matrix = np.vstack(expert_vectors).astype(
                np.float32,
                copy=False,
            )
        else:
            expert_matrix = np.zeros(
                (0, loss_computer.dataset.input_dim),
                dtype=np.float32,
            )
        if len(author_ids) > 0:
            for start in range(0, len(items), query_chunk_size):
                chunk = items[start : start + query_chunk_size]
                queries: list[np.ndarray] = []
                kept: list[tuple[str, int, set[str]]] = []
                for paper_id, node_position, role_id, gold in chunk:
                    role_idx = loss_computer.dataset.role_id_to_idx[role_id]
                    query = loss_computer.dataset.role_embeddings[role_idx].astype(
                        np.float32,
                        copy=False,
                    )
                    query_norm = float(np.linalg.norm(query))
                    if query_norm <= 1e-12:
                        continue
                    queries.append((query / query_norm).astype(np.float32, copy=False))
                    kept.append((paper_id, node_position, gold))
                if not queries:
                    continue

                query_matrix = np.vstack(queries).astype(np.float32, copy=False)
                scores = expert_matrix @ query_matrix.T
                for column_index, (paper_id, node_position, gold) in enumerate(kept):
                    column = scores[:, column_index]
                    retrieve_count = min(
                        len(column),
                        per_node_top_m + task_gold_sizes[paper_id],
                    )
                    if retrieve_count <= 0:
                        continue
                    if len(column) <= retrieve_count:
                        top_columns = np.argsort(-column)
                    else:
                        top_columns = np.argpartition(
                            -column,
                            retrieve_count - 1,
                        )[:retrieve_count]
                        top_columns = top_columns[np.argsort(-column[top_columns])]
                    ranked: list[str] = []
                    for author_column in top_columns:
                        author_id = str(author_ids[int(author_column)])
                        if author_id in gold:
                            continue
                        ranked.append(author_id)
                        if len(ranked) >= per_node_top_m:
                            break
                    rankings_by_paper[paper_id][node_position] = ranked

        if progress is not None and (
            node_number == total_nodes
            or node_number == 1
            or node_number % 100 == 0
        ):
            progress(f"hard_mining_nodes={node_number}/{total_nodes}")

    return {
        task.paper_id: balanced_round_robin_unique(
            rankings_by_paper[task.paper_id],
            excluded=task.author_ids,
            limit=hard_count,
        )
        for task in tasks
    }
