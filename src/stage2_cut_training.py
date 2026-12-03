"""Stage-2 edge-cut classifier training for taxonomy responsibility trees."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from src.stage1_smoke_training import choose_device, iter_jsonl, read_ids_tsv


@dataclass(frozen=True)
class Stage2CutPaths:
    role_descriptions_jsonl: Path
    role_ids_tsv: Path
    role_embeddings_npy: Path
    edge_labels_tsv: Path


@dataclass(frozen=True)
class Stage2CutConfig:
    model_type: str = "tree_passing"
    hidden_dim: int = 256
    tree_passes: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 10
    dev_frac: float = 0.15
    seed: int = 13
    device: str = "auto"
    max_edges: int = 0
    threshold: float = 0.5
    eval_train_each_epoch: bool = False
    count_loss_weight: float = 0.0


@dataclass(frozen=True)
class EdgeExample:
    paper_id: str
    parent_node_id: str
    child_node_id: str
    parent_role_idx: int
    child_role_idx: int
    scalars: tuple[float, ...]
    label: int
    loss_mask: float = 1.0


@dataclass(frozen=True)
class TreeExample:
    paper_id: str
    node_role_indices: tuple[int, ...]
    parent_indices: tuple[int, ...]
    child_indices: tuple[int, ...]
    edge_depths: tuple[int, ...]
    parent_node_ids: tuple[str, ...]
    child_node_ids: tuple[str, ...]
    scalars: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]
    loss_masks: tuple[float, ...]


def _float_value(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool_value(value: object) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if value is None:
        return 0.0
    text = str(value).strip().lower()
    return 1.0 if text in {"1", "true", "yes"} else 0.0


def load_role_rows(path: Path) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    for row in iter_jsonl(path):
        paper_id = str(row.get("paper_id") or "")
        node_id = str(row.get("node_id") or "")
        if paper_id and node_id:
            rows[(paper_id, node_id)] = row
    return rows


def role_scalars(parent: dict, child: dict) -> tuple[float, ...]:
    parent_weight = _float_value(parent.get("node_weight"), 1.0)
    child_weight = _float_value(child.get("node_weight"), 1.0)
    parent_depth = _float_value(parent.get("ancestor_depth"), 0.0)
    child_depth = _float_value(child.get("ancestor_depth"), 0.0)
    parent_covered = float(len(parent.get("covered_direct_fos") or []))
    child_covered = float(len(child.get("covered_direct_fos") or []))
    return (
        parent_weight,
        child_weight,
        child_weight - parent_weight,
        math.log1p(max(0.0, parent_depth)),
        math.log1p(max(0.0, child_depth)),
        math.log1p(max(0.0, parent_covered)),
        math.log1p(max(0.0, child_covered)),
        _bool_value(parent.get("is_root")),
        _bool_value(child.get("is_direct")),
    )


def load_edge_examples(paths: Stage2CutPaths, max_edges: int = 0) -> tuple[list[EdgeExample], np.ndarray]:
    role_ids = read_ids_tsv(paths.role_ids_tsv)
    role_id_to_idx = {role_id: idx for idx, role_id in enumerate(role_ids)}
    role_rows = load_role_rows(paths.role_descriptions_jsonl)
    embeddings = np.load(paths.role_embeddings_npy).astype(np.float32)
    if len(role_ids) != int(embeddings.shape[0]):
        raise ValueError("role ids and role embedding rows do not match")

    examples: list[EdgeExample] = []
    missing_roles = 0
    skipped_labels = 0
    with paths.edge_labels_tsv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            context_only = str(row.get("context_only") or "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
            if row.get("skip_reason") and not context_only:
                skipped_labels += 1
                continue
            paper_id = str(row["paper_id"])
            parent_node_id = str(row["parent_node_id"])
            child_node_id = str(row["child_node_id"])
            parent = role_rows.get((paper_id, parent_node_id))
            child = role_rows.get((paper_id, child_node_id))
            parent_role_id = f"{paper_id}::{parent_node_id}"
            child_role_id = f"{paper_id}::{child_node_id}"
            parent_idx = role_id_to_idx.get(parent_role_id)
            child_idx = role_id_to_idx.get(child_role_id)
            if parent is None or child is None or parent_idx is None or child_idx is None:
                missing_roles += 1
                continue
            examples.append(
                EdgeExample(
                    paper_id=paper_id,
                    parent_node_id=parent_node_id,
                    child_node_id=child_node_id,
                    parent_role_idx=parent_idx,
                    child_role_idx=child_idx,
                    scalars=role_scalars(parent, child),
                    label=int(row["label_cut"]),
                    loss_mask=_float_value(row.get("loss_mask"), 1.0),
                )
            )
            if max_edges > 0 and len(examples) >= max_edges:
                break

    if not examples:
        raise ValueError(
            "no usable Stage-2 edge examples loaded; check label/role embedding path alignment"
        )
    if missing_roles:
        print(f"stage2_missing_role_edges={missing_roles}", flush=True)
    if skipped_labels:
        print(f"stage2_skipped_labeled_edges={skipped_labels}", flush=True)
    return examples, embeddings


def offset_role_indices(examples: Sequence[EdgeExample], offset: int) -> list[EdgeExample]:
    """Move examples into a concatenated embedding table without changing labels."""
    if offset == 0:
        return list(examples)
    return [
        replace(
            example,
            parent_role_idx=example.parent_role_idx + offset,
            child_role_idx=example.child_role_idx + offset,
        )
        for example in examples
    ]


def load_inference_edge_examples(
    role_descriptions_jsonl: Path,
    role_ids_tsv: Path,
    role_embeddings_npy: Path,
) -> tuple[list[EdgeExample], np.ndarray]:
    """Build unlabeled parent-child edge examples from role-description trees."""
    role_ids = read_ids_tsv(role_ids_tsv)
    role_id_to_idx = {role_id: idx for idx, role_id in enumerate(role_ids)}
    role_rows = load_role_rows(role_descriptions_jsonl)
    embeddings = np.load(role_embeddings_npy).astype(np.float32)
    if len(role_ids) != int(embeddings.shape[0]):
        raise ValueError("role ids and role embedding rows do not match")

    examples: list[EdgeExample] = []
    missing_roles = 0
    for (paper_id, child_node_id), child in role_rows.items():
        child_idx = role_id_to_idx.get(f"{paper_id}::{child_node_id}")
        for parent_value in child.get("tree_parent_node_ids") or []:
            parent_node_id = str(parent_value)
            parent = role_rows.get((paper_id, parent_node_id))
            parent_idx = role_id_to_idx.get(f"{paper_id}::{parent_node_id}")
            if parent is None or parent_idx is None or child_idx is None:
                missing_roles += 1
                continue
            examples.append(
                EdgeExample(
                    paper_id=paper_id,
                    parent_node_id=parent_node_id,
                    child_node_id=child_node_id,
                    parent_role_idx=parent_idx,
                    child_role_idx=child_idx,
                scalars=role_scalars(parent, child),
                label=0,
                loss_mask=1.0,
            )
            )
    if not examples:
        raise ValueError("no Stage-2 inference edges found in role descriptions")
    if missing_roles:
        print(f"stage2_inference_missing_role_edges={missing_roles}", flush=True)
    return examples, embeddings


def predict_stage2_cut_edges(
    *,
    role_descriptions_jsonl: Path,
    role_ids_tsv: Path,
    role_embeddings_npy: Path,
    checkpoint_path: Path,
    model_type: str,
    hidden_dim: int,
    tree_passes: int,
    dropout: float,
    batch_size: int,
    device_name: str,
    threshold: float,
) -> list[dict[str, object]]:
    """Apply a trained Stage-2 edge classifier to unlabeled task trees."""
    examples, embeddings = load_inference_edge_examples(
        role_descriptions_jsonl,
        role_ids_tsv,
        role_embeddings_npy,
    )
    device = choose_device(device_name)
    embedding_tensor = torch.from_numpy(embeddings).to(device)
    if model_type == "edge_mlp_clean":
        model = CleanEdgeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
    elif model_type == "tree_context_clean":
        model = TreeContextCleanCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        ).to(device)
    elif model_type == "hybrid_tree_clean":
        model = HybridTreeCleanCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        ).to(device)
    elif model_type == "hybrid_tree":
        model = HybridTreeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        ).to(device)
    elif model_type == "tree_passing":
        model: nn.Module = TreePassingCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        ).to(device)
    elif model_type == "mlp":
        model = EdgeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=len(examples[0].scalars),
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
    else:
        raise ValueError(f"unsupported Stage-2 model_type: {model_type}")
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    if model_type in {
        "edge_mlp_clean",
        "tree_context_clean",
        "tree_passing",
        "hybrid_tree",
        "hybrid_tree_clean",
    }:
        loader = DataLoader(
            TreeCutDataset(group_tree_examples(examples)),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_trees,
        )
    else:
        loader = DataLoader(
            EdgeCutDataset(examples),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_edges,
        )
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            scalars = batch["scalars"].to(device)
            if model_type == "edge_mlp_clean":
                logits = model(
                    embedding_tensor[batch["node_role_idx"].to(device)],
                    batch["edge_index"].to(device),
                    scalars,
                )
            elif model_type in {
                "tree_context_clean",
                "tree_passing",
                "hybrid_tree",
                "hybrid_tree_clean",
            }:
                logits = model(
                    embedding_tensor[batch["node_role_idx"].to(device)],
                    batch["edge_index"].to(device),
                    batch["edge_depths"].to(device),
                    scalars,
                )
            else:
                parent_idx = batch["parent_idx"].to(device)
                child_idx = batch["child_idx"].to(device)
                logits = model(embedding_tensor[parent_idx], embedding_tensor[child_idx], scalars)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy().tolist()
            for idx, probability in enumerate(probabilities):
                score = float(probability)
                rows.append(
                    {
                        "paper_id": batch["paper_id"][idx],
                        "parent_node_id": batch["parent_node_id"][idx],
                        "child_node_id": batch["child_node_id"][idx],
                        "pred_score": f"{score:.10g}",
                        "pred_cut": int(score >= threshold),
                    }
                )
    return rows


class EdgeCutDataset(Dataset):
    def __init__(self, examples: Sequence[EdgeExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EdgeExample:
        return self.examples[index]


class TreeCutDataset(Dataset):
    def __init__(self, examples: Sequence[TreeExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> TreeExample:
        return self.examples[index]


def _tree_depths(node_count: int, parents: Sequence[int], children: Sequence[int]) -> list[int]:
    incoming = [0] * node_count
    child_lists: list[list[int]] = [[] for _ in range(node_count)]
    for parent, child in zip(parents, children):
        incoming[child] += 1
        child_lists[parent].append(child)
    queue = [idx for idx, degree in enumerate(incoming) if degree == 0]
    depths = [0] * node_count
    visited = 0
    while queue:
        parent = queue.pop()
        visited += 1
        for child in child_lists[parent]:
            depths[child] = max(depths[child], depths[parent] + 1)
            incoming[child] -= 1
            if incoming[child] == 0:
                queue.append(child)
    if visited != node_count:
        raise ValueError("Stage-2 role hierarchy contains a cycle")
    return depths


def group_tree_examples(examples: Sequence[EdgeExample]) -> list[TreeExample]:
    by_paper: dict[str, list[EdgeExample]] = {}
    for example in examples:
        by_paper.setdefault(example.paper_id, []).append(example)
    trees: list[TreeExample] = []
    for paper_id, edges in by_paper.items():
        node_to_local: dict[tuple[str, int], int] = {}
        node_role_indices: list[int] = []

        def local_index(node_id: str, role_idx: int) -> int:
            key = (node_id, role_idx)
            if key not in node_to_local:
                node_to_local[key] = len(node_role_indices)
                node_role_indices.append(role_idx)
            return node_to_local[key]

        parents = [local_index(edge.parent_node_id, edge.parent_role_idx) for edge in edges]
        children = [local_index(edge.child_node_id, edge.child_role_idx) for edge in edges]
        depths = _tree_depths(len(node_role_indices), parents, children)
        trees.append(
            TreeExample(
                paper_id=paper_id,
                node_role_indices=tuple(node_role_indices),
                parent_indices=tuple(parents),
                child_indices=tuple(children),
                edge_depths=tuple(depths[child] for child in children),
                parent_node_ids=tuple(edge.parent_node_id for edge in edges),
                child_node_ids=tuple(edge.child_node_id for edge in edges),
                scalars=tuple(edge.scalars for edge in edges),
                labels=tuple(edge.label for edge in edges),
                loss_masks=tuple(edge.loss_mask for edge in edges),
            )
        )
    return trees


def collate_edges(batch: Sequence[EdgeExample]) -> dict[str, object]:
    return {
        "paper_id": [item.paper_id for item in batch],
        "parent_node_id": [item.parent_node_id for item in batch],
        "child_node_id": [item.child_node_id for item in batch],
        "parent_idx": torch.tensor([item.parent_role_idx for item in batch], dtype=torch.long),
        "child_idx": torch.tensor([item.child_role_idx for item in batch], dtype=torch.long),
        "scalars": torch.tensor([item.scalars for item in batch], dtype=torch.float32),
        "labels": torch.tensor([item.label for item in batch], dtype=torch.float32),
        "loss_masks": torch.tensor(
            [item.loss_mask for item in batch],
            dtype=torch.float32,
        ),
    }


def collate_trees(batch: Sequence[TreeExample]) -> dict[str, object]:
    node_role_indices: list[int] = []
    parent_indices: list[int] = []
    child_indices: list[int] = []
    edge_depths: list[int] = []
    paper_ids: list[str] = []
    parent_node_ids: list[str] = []
    child_node_ids: list[str] = []
    scalars: list[tuple[float, ...]] = []
    labels: list[int] = []
    loss_masks: list[float] = []
    edge_tree_indices: list[int] = []
    node_offset = 0
    for tree_idx, tree in enumerate(batch):
        node_role_indices.extend(tree.node_role_indices)
        parent_indices.extend(node_offset + idx for idx in tree.parent_indices)
        child_indices.extend(node_offset + idx for idx in tree.child_indices)
        edge_depths.extend(tree.edge_depths)
        paper_ids.extend([tree.paper_id] * len(tree.parent_indices))
        parent_node_ids.extend(tree.parent_node_ids)
        child_node_ids.extend(tree.child_node_ids)
        scalars.extend(tree.scalars)
        labels.extend(tree.labels)
        loss_masks.extend(tree.loss_masks)
        edge_tree_indices.extend([tree_idx] * len(tree.parent_indices))
        node_offset += len(tree.node_role_indices)
    return {
        "paper_id": paper_ids,
        "parent_node_id": parent_node_ids,
        "child_node_id": child_node_ids,
        "node_role_idx": torch.tensor(node_role_indices, dtype=torch.long),
        "edge_index": torch.tensor([parent_indices, child_indices], dtype=torch.long),
        "edge_depths": torch.tensor(edge_depths, dtype=torch.long),
        "scalars": torch.tensor(scalars, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.float32),
        "loss_masks": torch.tensor(loss_masks, dtype=torch.float32),
        "edge_tree_idx": torch.tensor(edge_tree_indices, dtype=torch.long),
    }


class EdgeCutModel(nn.Module):
    def __init__(self, embedding_dim: int, scalar_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 4 + scalar_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, parent: Tensor, child: Tensor, scalars: Tensor) -> Tensor:
        parent = F.normalize(parent, dim=-1)
        child = F.normalize(child, dim=-1)
        cosine = (parent * child).sum(dim=-1, keepdim=True)
        features = torch.cat([parent, child, torch.abs(parent - child), parent * child, scalars, cosine], dim=-1)
        return self.net(features).squeeze(-1)


class TreePassingCutModel(nn.Module):
    """Bidirectional level-ordered message passing over a batch of task trees."""

    def __init__(
        self,
        embedding_dim: int,
        scalar_dim: int,
        hidden_dim: int,
        dropout: float,
        tree_passes: int,
    ) -> None:
        super().__init__()
        if tree_passes < 1:
            raise ValueError("tree_passes must be at least 1")
        self.tree_passes = tree_passes
        self.input_projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.up_message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.down_message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.up_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.down_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.edge_net = nn.Sequential(
            nn.Linear(hidden_dim * 4 + scalar_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _aggregate(messages: Tensor, targets: Tensor, node_count: int) -> Tensor:
        aggregate = messages.new_zeros((node_count, messages.shape[-1]))
        aggregate.index_add_(0, targets, messages)
        counts = messages.new_zeros((node_count, 1))
        counts.index_add_(0, targets, messages.new_ones((len(targets), 1)))
        return aggregate / counts.clamp_min(1.0)

    def _sweep(
        self,
        states: Tensor,
        edge_index: Tensor,
        edge_depths: Tensor,
        *,
        upward: bool,
    ) -> Tensor:
        parents, children = edge_index
        max_depth = int(edge_depths.max().item()) if edge_depths.numel() else 0
        levels: Iterable[int] = range(max_depth, 0, -1) if upward else range(1, max_depth + 1)
        message_layer = self.up_message if upward else self.down_message
        update_cell = self.up_update if upward else self.down_update
        for level in levels:
            edge_mask = edge_depths == level
            sources = children[edge_mask] if upward else parents[edge_mask]
            targets = parents[edge_mask] if upward else children[edge_mask]
            if targets.numel() == 0:
                continue
            aggregate = self._aggregate(message_layer(states[sources]), targets, len(states))
            target_mask = torch.zeros(len(states), dtype=torch.bool, device=states.device)
            target_mask[targets] = True
            updated = update_cell(aggregate, states)
            states = torch.where(target_mask.unsqueeze(-1), updated, states)
        return states

    def forward(
        self,
        node_embeddings: Tensor,
        edge_index: Tensor,
        edge_depths: Tensor,
        scalars: Tensor,
    ) -> Tensor:
        normalized = F.normalize(node_embeddings, dim=-1)
        states = self.input_projection(normalized)
        for _ in range(self.tree_passes):
            states = self._sweep(states, edge_index, edge_depths, upward=True)
            states = self._sweep(states, edge_index, edge_depths, upward=False)
            states = self.norm(states)
        parents, children = edge_index
        parent = states[parents]
        child = states[children]
        cosine = F.cosine_similarity(parent, child, dim=-1).unsqueeze(-1)
        features = torch.cat(
            [parent, child, torch.abs(parent - child), parent * child, scalars, cosine],
            dim=-1,
        )
        return self.edge_net(features).squeeze(-1)


class CleanEdgeCutModel(nn.Module):
    """Compact local edge scorer with no tree-context message passing.

    Each endpoint uses the same clean node representation as
    :class:`HybridTreeCleanCutModel`: normalized role embedding, log node
    weight, and one-hot root/direct/connector type.  The edge relation is only
    ``[parent, child, abs(parent - child)]`` so the comparison against the
    tree-enhanced model isolates the contribution of tree context.
    """

    NODE_ATTRIBUTE_DIM = 4

    def __init__(self, embedding_dim: int, scalar_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        if scalar_dim != 9:
            raise ValueError("CleanEdgeCutModel expects the nine legacy metadata scalars")
        self.node_input_dim = embedding_dim + self.NODE_ATTRIBUTE_DIM
        self.local_encoder = nn.Sequential(
            nn.Linear(self.node_input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _mean_node_values(values: Tensor, node_indices: Tensor, node_count: int) -> Tensor:
        sums = values.new_zeros((node_count, values.shape[-1]))
        sums.index_add_(0, node_indices, values)
        counts = values.new_zeros((node_count, 1))
        counts.index_add_(0, node_indices, values.new_ones((len(node_indices), 1)))
        return sums / counts.clamp_min(1.0)

    @classmethod
    def _node_attributes(cls, edge_index: Tensor, scalars: Tensor, node_count: int) -> Tensor:
        parents, children = edge_index
        endpoints = torch.cat([parents, children], dim=0)
        endpoint_weights = torch.cat([scalars[:, 0:1], scalars[:, 1:2]], dim=0)
        weights = cls._mean_node_values(endpoint_weights, endpoints, node_count)
        log_weights = torch.log1p(weights.clamp_min(0.0))

        root_values = scalars.new_zeros((node_count, 1))
        root_values.index_add_(0, parents, scalars[:, 7:8])
        root = root_values.clamp(0.0, 1.0)

        direct_values = scalars.new_zeros((node_count, 1))
        direct_values.index_add_(0, children, scalars[:, 8:9])
        direct = direct_values.clamp(0.0, 1.0) * (1.0 - root)
        connector = (1.0 - torch.maximum(root, direct)).clamp(0.0, 1.0)
        return torch.cat([log_weights, root, direct, connector], dim=-1)

    @staticmethod
    def _relation(parent: Tensor, child: Tensor) -> Tensor:
        return torch.cat([parent, child, torch.abs(parent - child)], dim=-1)

    def forward(self, node_embeddings: Tensor, edge_index: Tensor, scalars: Tensor) -> Tensor:
        normalized = F.normalize(node_embeddings, dim=-1)
        attributes = self._node_attributes(edge_index, scalars, len(normalized))
        node_inputs = torch.cat([normalized, attributes], dim=-1)
        parents, children = edge_index
        local = self.local_encoder(self._relation(node_inputs[parents], node_inputs[children]))
        return self.output(local).squeeze(-1)


class HybridTreeCutModel(TreePassingCutModel):
    """Residual fusion of the original raw edge MLP and tree context."""

    def __init__(
        self,
        embedding_dim: int,
        scalar_dim: int,
        hidden_dim: int,
        dropout: float,
        tree_passes: int,
    ) -> None:
        super().__init__(
            embedding_dim=embedding_dim,
            scalar_dim=scalar_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        )
        self.edge_net = nn.Identity()
        local_dim = embedding_dim * 4 + scalar_dim + 1
        context_dim = hidden_dim * 4 + scalar_dim + 1
        self.local_encoder = nn.Sequential(
            nn.Linear(local_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.context_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _edge_features(parent: Tensor, child: Tensor, scalars: Tensor) -> Tensor:
        cosine = F.cosine_similarity(parent, child, dim=-1).unsqueeze(-1)
        return torch.cat(
            [parent, child, torch.abs(parent - child), parent * child, scalars, cosine],
            dim=-1,
        )

    def forward(
        self,
        node_embeddings: Tensor,
        edge_index: Tensor,
        edge_depths: Tensor,
        scalars: Tensor,
    ) -> Tensor:
        normalized = F.normalize(node_embeddings, dim=-1)
        states = self.input_projection(normalized)
        for _ in range(self.tree_passes):
            states = self._sweep(states, edge_index, edge_depths, upward=True)
            states = self._sweep(states, edge_index, edge_depths, upward=False)
            states = self.norm(states)

        parents, children = edge_index
        local = self.local_encoder(
            self._edge_features(normalized[parents], normalized[children], scalars)
        )
        context = self.context_encoder(
            self._edge_features(states[parents], states[children], scalars)
        )
        gate = torch.sigmoid(self.context_gate(torch.cat([local, context], dim=-1)))
        fused = local + gate * context
        return self.output(fused).squeeze(-1)


class HybridTreeCleanCutModel(TreePassingCutModel):
    """Compact Hybrid Tree using node semantics, weight, and node type only.

    The nine legacy edge scalars are used only to recover a four-dimensional
    node attribute vector: log node weight and one-hot root/direct/connector
    type.  Both the local and contextual edge branches then use the same
    compact relation operator ``[parent, child, abs(parent - child)]``.
    """

    NODE_ATTRIBUTE_DIM = CleanEdgeCutModel.NODE_ATTRIBUTE_DIM

    def __init__(
        self,
        embedding_dim: int,
        scalar_dim: int,
        hidden_dim: int,
        dropout: float,
        tree_passes: int,
    ) -> None:
        if scalar_dim != 9:
            raise ValueError("HybridTreeCleanCutModel expects the nine legacy metadata scalars")
        super().__init__(
            embedding_dim=embedding_dim,
            scalar_dim=scalar_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        )
        self.edge_net = nn.Identity()
        self.node_input_dim = embedding_dim + self.NODE_ATTRIBUTE_DIM
        self.input_projection = nn.Sequential(
            nn.Linear(self.node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.local_encoder = nn.Sequential(
            nn.Linear(self.node_input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.context_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    _node_attributes = CleanEdgeCutModel._node_attributes

    @staticmethod
    def _relation(parent: Tensor, child: Tensor) -> Tensor:
        return torch.cat([parent, child, torch.abs(parent - child)], dim=-1)

    def forward(
        self,
        node_embeddings: Tensor,
        edge_index: Tensor,
        edge_depths: Tensor,
        scalars: Tensor,
    ) -> Tensor:
        normalized = F.normalize(node_embeddings, dim=-1)
        attributes = self._node_attributes(edge_index, scalars, len(normalized))
        node_inputs = torch.cat([normalized, attributes], dim=-1)

        states = self.input_projection(node_inputs)
        for _ in range(self.tree_passes):
            states = self._sweep(states, edge_index, edge_depths, upward=True)
            states = self._sweep(states, edge_index, edge_depths, upward=False)
            states = self.norm(states)

        parents, children = edge_index
        local = self.local_encoder(self._relation(node_inputs[parents], node_inputs[children]))
        context = self.context_encoder(self._relation(states[parents], states[children]))
        gate = torch.sigmoid(self.context_gate(torch.cat([local, context], dim=-1)))
        fused = local + gate * context
        return self.output(fused).squeeze(-1)


class TreeContextCleanCutModel(TreePassingCutModel):
    """Context-only counterpart of :class:`HybridTreeCleanCutModel`.

    It uses the same clean node representation and bidirectional TreeGRU
    encoder as the hybrid model, but removes the local relation branch and
    residual gate.  Edge decisions therefore depend only on the contextual
    endpoint states ``[h_parent, h_child, abs(h_parent - h_child)]``.
    """

    NODE_ATTRIBUTE_DIM = CleanEdgeCutModel.NODE_ATTRIBUTE_DIM

    def __init__(
        self,
        embedding_dim: int,
        scalar_dim: int,
        hidden_dim: int,
        dropout: float,
        tree_passes: int,
    ) -> None:
        if scalar_dim != 9:
            raise ValueError("TreeContextCleanCutModel expects the nine legacy metadata scalars")
        super().__init__(
            embedding_dim=embedding_dim,
            scalar_dim=scalar_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            tree_passes=tree_passes,
        )
        self.edge_net = nn.Identity()
        self.node_input_dim = embedding_dim + self.NODE_ATTRIBUTE_DIM
        self.input_projection = nn.Sequential(
            nn.Linear(self.node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    _node_attributes = CleanEdgeCutModel._node_attributes

    @staticmethod
    def _relation(parent: Tensor, child: Tensor) -> Tensor:
        return torch.cat([parent, child, torch.abs(parent - child)], dim=-1)

    def forward(
        self,
        node_embeddings: Tensor,
        edge_index: Tensor,
        edge_depths: Tensor,
        scalars: Tensor,
    ) -> Tensor:
        normalized = F.normalize(node_embeddings, dim=-1)
        attributes = self._node_attributes(edge_index, scalars, len(normalized))
        node_inputs = torch.cat([normalized, attributes], dim=-1)

        states = self.input_projection(node_inputs)
        for _ in range(self.tree_passes):
            states = self._sweep(states, edge_index, edge_depths, upward=True)
            states = self._sweep(states, edge_index, edge_depths, upward=False)
            states = self.norm(states)

        parents, children = edge_index
        context = self.context_encoder(self._relation(states[parents], states[children]))
        return self.output(context).squeeze(-1)


def split_by_paper(examples: Sequence[EdgeExample], dev_frac: float, seed: int) -> tuple[list[int], list[int]]:
    paper_ids = sorted({item.paper_id for item in examples})
    rng = random.Random(seed)
    rng.shuffle(paper_ids)
    dev_size = max(1, int(round(len(paper_ids) * dev_frac))) if dev_frac > 0.0 and len(paper_ids) > 1 else 0
    dev_papers = set(paper_ids[:dev_size])
    train_indices: list[int] = []
    dev_indices: list[int] = []
    for idx, item in enumerate(examples):
        if item.paper_id in dev_papers:
            dev_indices.append(idx)
        else:
            train_indices.append(idx)
    if not train_indices or not dev_indices:
        raise ValueError("paper split produced an empty train or dev split")
    return train_indices, dev_indices


def roc_auc_score(labels: Sequence[int], scores: Sequence[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda idx: scores[idx])
    rank_sum = 0.0
    idx = 0
    while idx < len(order):
        end = idx + 1
        while end < len(order) and scores[order[end]] == scores[order[idx]]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for pos in range(idx, end):
            if labels[order[pos]] == 1:
                rank_sum += avg_rank
        idx = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision_score(labels: Sequence[int], scores: Sequence[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    hits = 0
    precision_sum = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx] == 1:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def binary_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, float]:
    preds = [1 if score >= threshold else 0 for score in scores]
    tp = sum(1 for y, pred in zip(labels, preds) if y == 1 and pred == 1)
    fp = sum(1 for y, pred in zip(labels, preds) if y == 0 and pred == 1)
    fn = sum(1 for y, pred in zip(labels, preds) if y == 1 and pred == 0)
    tn = sum(1 for y, pred in zip(labels, preds) if y == 0 and pred == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "edges": float(len(labels)),
        "positive_edges": float(sum(labels)),
        "positive_rate": float(sum(labels) / len(labels)) if labels else 0.0,
        "accuracy": float((tp + tn) / len(labels)) if labels else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
    }


def _json_ready(metrics: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and math.isnan(value):
            out[key] = None
        else:
            out[key] = value
    return out


def forward_stage2_batch(
    model: nn.Module,
    batch: dict[str, object],
    embedding_tensor: Tensor,
    device: torch.device,
    model_type: str,
) -> Tensor:
    scalars = batch["scalars"].to(device)
    if model_type == "edge_mlp_clean":
        return model(
            embedding_tensor[batch["node_role_idx"].to(device)],
            batch["edge_index"].to(device),
            scalars,
        )
    if model_type in {"tree_context_clean", "tree_passing", "hybrid_tree", "hybrid_tree_clean"}:
        return model(
            embedding_tensor[batch["node_role_idx"].to(device)],
            batch["edge_index"].to(device),
            batch["edge_depths"].to(device),
            scalars,
        )
    if model_type == "mlp":
        parent_idx = batch["parent_idx"].to(device)
        child_idx = batch["child_idx"].to(device)
        return model(embedding_tensor[parent_idx], embedding_tensor[child_idx], scalars)
    raise ValueError(f"unsupported Stage-2 model_type: {model_type}")


def masked_binary_loss(
    loss_fn: nn.Module,
    logits: Tensor,
    labels: Tensor,
    loss_masks: Tensor,
) -> Tensor:
    """Average an unreduced edge loss over labeled edges only."""

    losses = loss_fn(logits, labels)
    if losses.ndim == 0:
        raise ValueError("masked_binary_loss requires an unreduced loss function")
    masks = loss_masks.to(device=losses.device, dtype=losses.dtype)
    return torch.sum(losses * masks) / torch.sum(masks).clamp_min(1.0)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    embedding_tensor: Tensor,
    device: torch.device,
    threshold: float,
    model_type: str,
    loss_fn: nn.Module | None = None,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    rows: list[dict[str, object]] = []
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            y = batch["labels"].to(device)
            loss_masks = batch["loss_masks"].to(device)
            logits = forward_stage2_batch(model, batch, embedding_tensor, device, model_type)
            if loss_fn is not None:
                losses.append(
                    float(
                        masked_binary_loss(
                            loss_fn,
                            logits,
                            y,
                            loss_masks,
                        )
                        .detach()
                        .cpu()
                    )
                )
            prob = torch.sigmoid(logits).detach().cpu().numpy().tolist()
            batch_labels = [int(v) for v in batch["labels"].detach().cpu().numpy().tolist()]
            batch_loss_masks = [
                float(v)
                for v in batch["loss_masks"].detach().cpu().numpy().tolist()
            ]
            labels.extend(
                label
                for label, mask in zip(batch_labels, batch_loss_masks)
                if mask > 0.0
            )
            scores.extend(
                float(score)
                for score, mask in zip(prob, batch_loss_masks)
                if mask > 0.0
            )
            for idx, score in enumerate(prob):
                rows.append(
                    {
                        "paper_id": batch["paper_id"][idx],
                        "parent_node_id": batch["parent_node_id"][idx],
                        "child_node_id": batch["child_node_id"][idx],
                        "label_cut": batch_labels[idx],
                        "loss_mask": batch_loss_masks[idx],
                        "pred_score": f"{float(score):.10g}",
                        "pred_cut": int(float(score) >= threshold),
                    }
                )
    metrics = binary_metrics(labels, scores, threshold)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics, rows


def write_tsv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def train_stage2_cut_classifier(
    paths: Stage2CutPaths,
    config: Stage2CutConfig,
    out_dir: Path,
    dev_paths: Stage2CutPaths | None = None,
) -> dict[str, object]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    examples, embeddings = load_edge_examples(paths, max_edges=config.max_edges)
    if dev_paths is None:
        train_indices, dev_indices = split_by_paper(examples, config.dev_frac, config.seed)
    else:
        dev_examples, dev_embeddings = load_edge_examples(dev_paths, max_edges=config.max_edges)
        if embeddings.shape[1] != dev_embeddings.shape[1]:
            raise ValueError("train and explicit dev role embedding dimensions do not match")
        train_count = len(examples)
        examples.extend(offset_role_indices(dev_examples, len(embeddings)))
        embeddings = np.concatenate([embeddings, dev_embeddings], axis=0)
        train_indices = list(range(train_count))
        dev_indices = list(range(train_count, len(examples)))

    if config.model_type not in {
        "edge_mlp_clean",
        "tree_context_clean",
        "mlp",
        "tree_passing",
        "hybrid_tree",
        "hybrid_tree_clean",
    }:
        raise ValueError(f"unsupported Stage-2 model_type: {config.model_type}")
    if config.count_loss_weight < 0.0:
        raise ValueError("count_loss_weight must be non-negative")
    if config.model_type in {"edge_mlp_clean", "mlp"} and config.count_loss_weight > 0.0:
        raise ValueError("count_loss_weight is only supported for whole-tree models")
    train_examples = [examples[idx] for idx in train_indices]
    dev_examples = [examples[idx] for idx in dev_indices]
    if config.model_type in {
        "edge_mlp_clean",
        "tree_context_clean",
        "tree_passing",
        "hybrid_tree",
        "hybrid_tree_clean",
    }:
        train_subset: Dataset = TreeCutDataset(group_tree_examples(train_examples))
        dev_subset: Dataset = TreeCutDataset(group_tree_examples(dev_examples))
        collate_fn = collate_trees
    else:
        train_subset = EdgeCutDataset(train_examples)
        dev_subset = EdgeCutDataset(dev_examples)
        collate_fn = collate_edges
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
    )
    eval_train_loader = DataLoader(train_subset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_subset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

    device = choose_device(config.device)
    embedding_tensor = torch.from_numpy(embeddings).to(device)
    scalar_dim = len(examples[0].scalars)
    if config.model_type == "edge_mlp_clean":
        model = CleanEdgeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        ).to(device)
    elif config.model_type == "tree_context_clean":
        model = TreeContextCleanCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            tree_passes=config.tree_passes,
        ).to(device)
    elif config.model_type == "hybrid_tree_clean":
        model = HybridTreeCleanCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            tree_passes=config.tree_passes,
        ).to(device)
    elif config.model_type == "hybrid_tree":
        model = HybridTreeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            tree_passes=config.tree_passes,
        ).to(device)
    elif config.model_type == "tree_passing":
        model: nn.Module = TreePassingCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            tree_passes=config.tree_passes,
        ).to(device)
    else:
        model = EdgeCutModel(
            embedding_dim=int(embeddings.shape[1]),
            scalar_dim=scalar_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        ).to(device)

    train_labels = [
        examples[idx].label
        for idx in train_indices
        if examples[idx].loss_mask > 0.0
    ]
    positives = sum(train_labels)
    negatives = len(train_labels) - positives
    pos_weight_value = negatives / positives if positives > 0 else 1.0
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight_value,
            device=device,
            dtype=torch.float32,
        ),
        reduction="none",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    run_config = {
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "dev_paths": (
            {key: str(value) for key, value in asdict(dev_paths).items()}
            if dev_paths is not None
            else None
        ),
        "config": asdict(config),
        "input_dim": int(embeddings.shape[1]),
        "scalar_dim": scalar_dim,
        "examples": len(examples),
        "train_edges": len(train_indices),
        "dev_edges": len(dev_indices),
        "train_labeled_edges": sum(
            examples[idx].loss_mask > 0.0 for idx in train_indices
        ),
        "dev_labeled_edges": sum(
            examples[idx].loss_mask > 0.0 for idx in dev_indices
        ),
        "train_papers": len({examples[idx].paper_id for idx in train_indices}),
        "dev_papers": len({examples[idx].paper_id for idx in dev_indices}),
        "explicit_dev_split": dev_paths is not None,
        "train_batches_are_trees": config.model_type in {
            "edge_mlp_clean",
            "tree_context_clean",
            "tree_passing",
            "hybrid_tree",
            "hybrid_tree_clean",
        },
        "pos_weight": pos_weight_value,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    epoch_rows: list[dict[str, object]] = []
    best_dev_f1 = -1.0
    best_epoch = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for batch in train_loader:
            labels = batch["labels"].to(device)
            loss_masks = batch["loss_masks"].to(device)
            logits = forward_stage2_batch(
                model,
                batch,
                embedding_tensor,
                device,
                config.model_type,
            )
            loss = masked_binary_loss(
                loss_fn,
                logits,
                labels,
                loss_masks,
            )
            if config.count_loss_weight > 0.0:
                if "edge_tree_idx" not in batch:
                    raise ValueError("count_loss_weight requires whole-tree batches")
                edge_tree_idx = batch["edge_tree_idx"].to(device)
                tree_count = int(edge_tree_idx.max().item()) + 1
                predicted_counts = logits.new_zeros(tree_count)
                gold_counts = logits.new_zeros(tree_count)
                edge_counts = logits.new_zeros(tree_count)
                predicted_counts.index_add_(
                    0,
                    edge_tree_idx,
                    torch.sigmoid(logits) * loss_masks,
                )
                gold_counts.index_add_(
                    0,
                    edge_tree_idx,
                    labels * loss_masks,
                )
                edge_counts.index_add_(0, edge_tree_idx, loss_masks)
                scale = edge_counts.sqrt().clamp_min(1.0)
                count_loss = F.smooth_l1_loss(
                    predicted_counts / scale,
                    gold_counts / scale,
                )
                loss = loss + config.count_loss_weight * count_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        train_metrics: dict[str, float] = {}
        if config.eval_train_each_epoch:
            train_metrics, _ = evaluate(
                model, eval_train_loader, embedding_tensor, device, config.threshold, config.model_type, loss_fn
            )
        dev_metrics, dev_predictions = evaluate(
            model, dev_loader, embedding_tensor, device, config.threshold, config.model_type, loss_fn
        )
        row = {
            "epoch": epoch,
            "train_loss": f"{float(np.mean(batch_losses)):.10g}",
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"dev_{key}": value for key, value in dev_metrics.items()},
        }
        epoch_rows.append(row)
        write_tsv(out_dir / "epoch_metrics.tsv", epoch_rows)
        if dev_metrics["f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            write_tsv(out_dir / "dev_predictions.tsv", dev_predictions)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(batch_losses)), 6),
                    "dev_precision": round(dev_metrics["precision"], 6),
                    "dev_recall": round(dev_metrics["recall"], 6),
                    "dev_f1": round(dev_metrics["f1"], 6),
                    "dev_auc": None if math.isnan(dev_metrics["roc_auc"]) else round(dev_metrics["roc_auc"], 6),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    try:
        best_state = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=True)
    except TypeError:
        best_state = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best_state)
    final_train_metrics, train_predictions = evaluate(
        model, eval_train_loader, embedding_tensor, device, config.threshold, config.model_type, loss_fn
    )
    final_dev_metrics, dev_predictions = evaluate(
        model, dev_loader, embedding_tensor, device, config.threshold, config.model_type, loss_fn
    )
    write_tsv(out_dir / "train_predictions.tsv", train_predictions)
    write_tsv(out_dir / "dev_predictions.tsv", dev_predictions)

    summary = {
        **run_config,
        "best_epoch": best_epoch,
        "train_metrics": _json_ready(final_train_metrics),
        "dev_metrics": _json_ready(final_dev_metrics),
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
