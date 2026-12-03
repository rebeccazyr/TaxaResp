from types import SimpleNamespace
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import task_node_expert_scores
from src.stage1_smoke_training import Stage1ProjectionModel, Stage1Task


def test_teacher_scores_apply_both_stage1_projection_heads() -> None:
    task = Stage1Task(
        paper_id="paper",
        author_ids=["author"],
        role_record_ids=["role"],
        node_ids=["node"],
        node_names=["Node"],
    )
    assigner = SimpleNamespace(
        history_embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        author_root_indices={},
        node_to_author_indices={"node": {"author": {0: 2.0, 1: 1.0}}},
        role_query=lambda _: np.asarray([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0),
    )
    model = Stage1ProjectionModel(2, 2)
    with torch.no_grad():
        model.role_proj.weight.copy_(torch.tensor([[1.0, 0.5], [0.0, 1.0]]))
        model.expert_proj.weight.copy_(torch.tensor([[0.5, 0.0], [1.0, 1.0]]))

    scores, counts = task_node_expert_scores(
        task,
        assigner,
        projection_model=model,
        device=torch.device("cpu"),
    )

    raw_query = torch.tensor([[1.0, 1.0]]) / np.sqrt(2.0)
    raw_expert = torch.tensor([[2.0, 1.0]])
    raw_expert = F.normalize(raw_expert, dim=-1)
    expected = float(
        (
            F.normalize(model.role_proj(raw_query), dim=-1)
            * F.normalize(model.expert_proj(raw_expert), dim=-1)
        ).sum()
    )
    assert counts == {"node": 1}
    assert np.isclose(scores[("node", "author")], expected, atol=1e-7)


def test_teacher_scores_preserve_raw_cosine_without_checkpoint() -> None:
    task = Stage1Task(
        paper_id="paper",
        author_ids=["author"],
        role_record_ids=["role"],
        node_ids=["node"],
        node_names=["Node"],
    )
    assigner = SimpleNamespace(
        history_embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        author_root_indices={},
        node_to_author_indices={"node": {"author": {0: 1.0, 1: 1.0}}},
        role_query=lambda _: np.asarray([1.0, 0.0], dtype=np.float32),
    )

    scores, _ = task_node_expert_scores(task, assigner)

    assert np.isclose(scores[("node", "author")], 1.0 / np.sqrt(2.0), atol=1e-7)
