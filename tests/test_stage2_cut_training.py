from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage2_cut_training import (  # noqa: E402
    CleanEdgeCutModel,
    EdgeExample,
    HybridTreeCleanCutModel,
    HybridTreeCutModel,
    TreeContextCleanCutModel,
    TreePassingCutModel,
    Stage2CutPaths,
    collate_trees,
    forward_stage2_batch,
    group_tree_examples,
    load_edge_examples,
    masked_binary_loss,
    offset_role_indices,
)


def _edge(parent: str, child: str, parent_idx: int, child_idx: int) -> EdgeExample:
    return EdgeExample(
        paper_id="paper-1",
        parent_node_id=parent,
        child_node_id=child,
        parent_role_idx=parent_idx,
        child_role_idx=child_idx,
        scalars=(0.0,) * 9,
        label=0,
    )


def test_group_tree_examples_computes_topological_edge_depths() -> None:
    trees = group_tree_examples(
        [
            _edge("root", "left", 0, 1),
            _edge("left", "leaf", 1, 2),
            _edge("root", "right", 0, 3),
        ]
    )

    assert len(trees) == 1
    assert trees[0].edge_depths == (1, 2, 1)


def test_tree_passing_model_batches_trees_and_backpropagates() -> None:
    trees = group_tree_examples(
        [
            _edge("root", "left", 0, 1),
            _edge("left", "leaf", 1, 2),
            _edge("root", "right", 0, 3),
        ]
    )
    batch = collate_trees(trees)
    role_embeddings = torch.randn(4, 8)
    model = TreePassingCutModel(
        embedding_dim=8,
        scalar_dim=9,
        hidden_dim=16,
        dropout=0.0,
        tree_passes=2,
    )

    logits = model(
        role_embeddings[batch["node_role_idx"]],
        batch["edge_index"],
        batch["edge_depths"],
        batch["scalars"],
    )
    logits.sum().backward()

    assert logits.shape == (3,)
    assert model.input_projection[0].weight.grad is not None


def test_hybrid_tree_preserves_raw_edge_branch_and_tree_membership() -> None:
    trees = group_tree_examples(
        [
            _edge("root", "left", 0, 1),
            _edge("left", "leaf", 1, 2),
            _edge("root", "right", 0, 3),
        ]
    )
    batch = collate_trees(trees)
    role_embeddings = torch.randn(4, 8)
    model = HybridTreeCutModel(
        embedding_dim=8,
        scalar_dim=9,
        hidden_dim=16,
        dropout=0.0,
        tree_passes=1,
    )

    logits = model(
        role_embeddings[batch["node_role_idx"]],
        batch["edge_index"],
        batch["edge_depths"],
        batch["scalars"],
    )
    logits.sum().backward()

    assert logits.shape == (3,)
    assert batch["edge_tree_idx"].tolist() == [0, 0, 0]
    assert model.local_encoder[0].weight.grad is not None
    assert model.up_message.weight.grad is not None
    routed_logits = forward_stage2_batch(
        model,
        batch,
        role_embeddings,
        torch.device("cpu"),
        "hybrid_tree",
    )
    assert routed_logits.shape == (3,)


def test_hybrid_tree_clean_uses_compact_node_attributes_and_relation() -> None:
    examples = [
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="root",
            child_node_id="direct",
            parent_role_idx=0,
            child_role_idx=1,
            scalars=(2.0, 0.5, -1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            label=1,
        ),
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="direct",
            child_node_id="connector",
            parent_role_idx=1,
            child_role_idx=2,
            scalars=(0.5, 0.25, -0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            label=0,
        ),
    ]
    batch = collate_trees(group_tree_examples(examples))
    role_embeddings = torch.randn(3, 8)
    model = HybridTreeCleanCutModel(
        embedding_dim=8,
        scalar_dim=9,
        hidden_dim=16,
        dropout=0.0,
        tree_passes=1,
    )

    attributes = model._node_attributes(
        batch["edge_index"],
        batch["scalars"],
        node_count=3,
    )
    logits = forward_stage2_batch(
        model,
        batch,
        role_embeddings,
        torch.device("cpu"),
        "hybrid_tree_clean",
    )
    logits.sum().backward()

    assert attributes.shape == (3, 4)
    assert attributes[:, 1:].tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    assert model.local_encoder[0].in_features == (8 + 4) * 3
    assert logits.shape == (2,)
    assert model.local_encoder[0].weight.grad is not None
    assert model.up_message.weight.grad is not None


def test_tree_context_clean_removes_local_branch_and_uses_tree_context() -> None:
    examples = [
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="root",
            child_node_id="direct",
            parent_role_idx=0,
            child_role_idx=1,
            scalars=(2.0, 0.5, -1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            label=1,
        ),
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="direct",
            child_node_id="connector",
            parent_role_idx=1,
            child_role_idx=2,
            scalars=(0.5, 0.25, -0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            label=0,
        ),
    ]
    batch = collate_trees(group_tree_examples(examples))
    role_embeddings = torch.randn(3, 8)
    model = TreeContextCleanCutModel(
        embedding_dim=8,
        scalar_dim=9,
        hidden_dim=16,
        dropout=0.0,
        tree_passes=1,
    )

    logits = forward_stage2_batch(
        model,
        batch,
        role_embeddings,
        torch.device("cpu"),
        "tree_context_clean",
    )
    logits.sum().backward()

    assert model.context_encoder[0].in_features == 16 * 3
    assert logits.shape == (2,)
    assert not hasattr(model, "local_encoder")
    assert not hasattr(model, "context_gate")
    assert model.context_encoder[0].weight.grad is not None
    assert model.up_message.weight.grad is not None


def test_clean_edge_mlp_matches_clean_local_representation_without_tree_context() -> None:
    examples = [
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="root",
            child_node_id="direct",
            parent_role_idx=0,
            child_role_idx=1,
            scalars=(2.0, 0.5, -1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            label=1,
        ),
        EdgeExample(
            paper_id="paper-1",
            parent_node_id="direct",
            child_node_id="connector",
            parent_role_idx=1,
            child_role_idx=2,
            scalars=(0.5, 0.25, -0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            label=0,
        ),
    ]
    batch = collate_trees(group_tree_examples(examples))
    role_embeddings = torch.randn(3, 8)
    model = CleanEdgeCutModel(
        embedding_dim=8,
        scalar_dim=9,
        hidden_dim=16,
        dropout=0.0,
    )

    logits = forward_stage2_batch(
        model,
        batch,
        role_embeddings,
        torch.device("cpu"),
        "edge_mlp_clean",
    )
    logits.sum().backward()

    assert model.local_encoder[0].in_features == (8 + 4) * 3
    assert logits.shape == (2,)
    assert model.local_encoder[0].weight.grad is not None
    assert not any("message" in name or "update" in name for name, _ in model.named_parameters())


def test_offset_role_indices_preserves_edge_identity_and_labels() -> None:
    example = _edge("root", "leaf", 3, 7)
    shifted = offset_role_indices([example], 11)

    assert shifted[0].parent_role_idx == 14
    assert shifted[0].child_role_idx == 18
    assert shifted[0].paper_id == example.paper_id
    assert shifted[0].label == example.label
    assert example.parent_role_idx == 3


def test_context_only_edge_is_loaded_but_masked_from_loss(tmp_path: Path) -> None:
    roles = tmp_path / "roles.jsonl"
    role_ids = tmp_path / "role_ids.tsv"
    embeddings = tmp_path / "embeddings.npy"
    labels = tmp_path / "labels.tsv"
    roles.write_text(
        "\n".join(
            [
                '{"paper_id":"p","node_id":"root","is_root":true,"node_weight":1}',
                (
                    '{"paper_id":"p","node_id":"child","tree_parent_node_ids":["root"],'
                    '"is_direct":true,"node_weight":1}'
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    role_ids.write_text("id\np::root\np::child\n", encoding="utf-8")
    np.save(embeddings, np.ones((2, 4), dtype=np.float32))
    labels.write_text(
        (
            "paper_id\tparent_node_id\tchild_node_id\tlabel_cut\tloss_mask\t"
            "context_only\tskip_reason\n"
            "p\troot\tchild\t0\t0\t1\tmissing_child_positive_candidate_set\n"
        ),
        encoding="utf-8",
    )

    examples, _ = load_edge_examples(
        Stage2CutPaths(
            role_descriptions_jsonl=roles,
            role_ids_tsv=role_ids,
            role_embeddings_npy=embeddings,
            edge_labels_tsv=labels,
        )
    )

    assert len(examples) == 1
    assert examples[0].loss_mask == 0.0


def test_masked_binary_loss_ignores_context_only_edge() -> None:
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    logits = torch.tensor([0.0, -100.0], requires_grad=True)
    labels = torch.tensor([1.0, 1.0])
    masks = torch.tensor([1.0, 0.0])

    loss = masked_binary_loss(loss_fn, logits, labels, masks)
    loss.backward()

    assert torch.isclose(loss, torch.tensor(np.log(2.0), dtype=torch.float32))
    assert logits.grad is not None
    assert logits.grad[1].item() == 0.0
