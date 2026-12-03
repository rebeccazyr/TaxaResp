from types import SimpleNamespace

import numpy as np
import torch

from src.stage1_smoke_training import (
    PrecomputedNegativeSchedule,
    Stage1LossComputer,
    Stage1ProjectionModel,
    Stage1Task,
    TrainConfig,
    deterministic_global_negative_sample,
    resolve_stage1_objective_modes,
)


def test_deterministic_global_negative_sample_varies_by_round():
    pool = ["a", "b", "c", "d", "e", "f"]
    first = deterministic_global_negative_sample(
        pool,
        ["a"],
        3,
        seed=13,
        sample_round=1,
        paper_id="p1",
    )
    repeated = deterministic_global_negative_sample(
        pool,
        ["a"],
        3,
        seed=13,
        sample_round=1,
        paper_id="p1",
    )
    second = deterministic_global_negative_sample(
        pool,
        ["a"],
        3,
        seed=13,
        sample_round=2,
        paper_id="p1",
    )

    assert first == repeated
    assert first != second
    assert len(first) == len(set(first)) == 3
    assert "a" not in first


def test_precomputed_negative_schedule_loads_task_round(tmp_path):
    path = tmp_path / "schedule.npz"
    np.savez(
        path,
        paper_ids=np.asarray(["p1"]),
        author_ids=np.asarray(["a", "b", "c"]),
        seed=np.asarray(13, dtype=np.int64),
        prox_threshold=np.asarray(0.2, dtype=np.float64),
        w_near=np.asarray(0.1, dtype=np.float64),
        w_far=np.asarray(1.0, dtype=np.float64),
        prox_beta=np.asarray(5.0, dtype=np.float64),
        prox_bias=np.asarray(1.0, dtype=np.float64),
        negative_author_indices=np.asarray([[[1, 2]], [[2, 1]]], dtype=np.int32),
        reliability_weights=np.asarray([[[0.9, 0.8]], [[0.7, 0.6]]], dtype=np.float32),
    )
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a"],
        role_record_ids=[],
        node_ids=[],
        node_names=[],
    )

    schedule = PrecomputedNegativeSchedule(
        path,
        expected_author_ids=["a", "b", "c"],
        expected_tasks=[task],
        expected_epochs=2,
        expected_sample_size=2,
        expected_seed=13,
        expected_prox_threshold=0.2,
        expected_w_near=0.1,
        expected_w_far=1.0,
        expected_prox_beta=5.0,
        expected_prox_bias=1.0,
    )

    author_ids, weights = schedule.task_values(task, sample_round=2)
    assert author_ids == ["c", "b"]
    assert np.allclose(weights, [0.7, 0.6])


def test_stage1_loss_uses_schedule_without_loading_citation_graph(tmp_path):
    schedule_path = tmp_path / "schedule.npz"
    np.savez(
        schedule_path,
        paper_ids=np.asarray(["p1"]),
        author_ids=np.asarray(["a", "b", "c"]),
        seed=np.asarray(13, dtype=np.int64),
        prox_threshold=np.asarray(0.2, dtype=np.float64),
        w_near=np.asarray(0.1, dtype=np.float64),
        w_far=np.asarray(1.0, dtype=np.float64),
        prox_beta=np.asarray(20.0, dtype=np.float64),
        prox_bias=np.asarray(1.0, dtype=np.float64),
        negative_author_indices=np.asarray([[[1, 2]]], dtype=np.int32),
        reliability_weights=np.asarray([[[0.9, 0.8]]], dtype=np.float32),
    )
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a"],
        role_record_ids=["r1"],
        node_ids=["n1"],
        node_names=["Node"],
    )
    dataset = SimpleNamespace(
        role_embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
        history_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
            dtype=np.float32,
        ),
        author_ids=["a", "b", "c"],
        tasks=[task],
        role_id_to_idx={"r1": 0},
        author_node_history_weights={
            "a": {"n1": [(0, 1.0)]},
            "b": {"n1": [(1, 1.0)]},
            "c": {"n1": [(2, 1.0)]},
        },
        input_dim=2,
    )
    config = TrainConfig(
        projection_dim=2,
        init_mode="identity",
        negative_mode="v7",
        negative_pool_mode="global",
        global_negative_sample_size=2,
        prox_threshold=0.2,
        negative_schedule_npz=str(schedule_path),
        epochs=1,
        device="cpu",
    )
    model = Stage1ProjectionModel(2, 2)
    model.init_identity()
    loss_computer = Stage1LossComputer(
        dataset,
        config,
        torch.device("cpu"),
        citation_weights=None,
    )
    loss_computer.sample_round = 1

    loss, metrics = loss_computer.compute_batch_loss(model, [task])

    assert torch.isfinite(loss)
    assert metrics.nodes_used == 1
    assert metrics.nodes_skipped_no_positive == 0


def test_all_members_positive_mode_penalizes_weak_team_member():
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a", "b"],
        role_record_ids=["r1"],
        node_ids=["n1"],
        node_names=["Node"],
    )
    dataset = SimpleNamespace(
        role_embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
        history_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]],
            dtype=np.float32,
        ),
        author_ids=["a", "b", "c"],
        tasks=[task],
        role_id_to_idx={"r1": 0},
        author_node_history_weights={
            "a": {"n1": [(0, 1.0)]},
            "b": {"n1": [(1, 1.0)]},
            "c": {"n1": [(2, 1.0)]},
        },
        input_dim=2,
    )
    model = Stage1ProjectionModel(2, 2)
    model.init_identity()
    common = dict(
        projection_dim=2,
        init_mode="identity",
        negative_mode="v1",
        negative_pool_mode="global",
        global_negative_sample_size=1,
        device="cpu",
    )
    mil = Stage1LossComputer(
        dataset,
        TrainConfig(**common, positive_pool_mode="mil"),
        torch.device("cpu"),
    )
    all_members = Stage1LossComputer(
        dataset,
        TrainConfig(**common, positive_pool_mode="all_members"),
        torch.device("cpu"),
    )

    mil_loss, mil_metrics = mil.compute_batch_loss(model, [task])
    all_members_loss, all_members_metrics = all_members.compute_batch_loss(
        model,
        [task],
    )

    assert all_members_loss > mil_loss
    assert mil_metrics.nodes_used == all_members_metrics.nodes_used == 1


def test_uniform_negative_reliability_ignores_scheduled_pu_weights():
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a"],
        role_record_ids=[],
        node_ids=[],
        node_names=[],
    )
    dataset = SimpleNamespace(
        role_embeddings=np.zeros((0, 2), dtype=np.float32),
        history_embeddings=np.zeros((0, 2), dtype=np.float32),
        author_ids=["a", "b", "c"],
        tasks=[task],
        role_id_to_idx={},
        author_node_history_weights={},
        input_dim=2,
    )
    loss_computer = Stage1LossComputer(
        dataset,
        TrainConfig(
            projection_dim=2,
            negative_mode="v7",
            negative_reliability_mode="uniform",
            device="cpu",
        ),
        torch.device("cpu"),
    )

    weights = loss_computer.effective_negative_weights(
        task,
        ["b", "c"],
        scheduled_weights=np.asarray([0.1, 0.6], dtype=np.float32),
    )

    assert torch.equal(weights, torch.ones(2))


def test_pairwise_uniform_objective_binds_both_components():
    assert resolve_stage1_objective_modes(
        "pairwise_uniform",
        "mil",
        "citation_pu",
    ) == ("all_members", "uniform")


def test_pairwise_uniform_loss_matches_mean_independent_nce():
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a", "b"],
        role_record_ids=["r1"],
        node_ids=["n1"],
        node_names=["Node"],
    )
    dataset = SimpleNamespace(
        role_embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
        history_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]],
            dtype=np.float32,
        ),
        author_ids=["a", "b", "c"],
        tasks=[task],
        role_id_to_idx={"r1": 0},
        author_node_history_weights={
            "a": {"n1": [(0, 1.0)]},
            "b": {"n1": [(1, 1.0)]},
            "c": {"n1": [(2, 1.0)]},
        },
        input_dim=2,
    )
    model = Stage1ProjectionModel(2, 2)
    model.init_identity()
    config = TrainConfig(
        projection_dim=2,
        init_mode="identity",
        tau=1.0,
        objective_mode="pairwise_uniform",
        positive_pool_mode="all_members",
        negative_mode="v1",
        negative_pool_mode="global",
        global_negative_sample_size=1,
        negative_reliability_mode="uniform",
        device="cpu",
    )
    loss_computer = Stage1LossComputer(
        dataset,
        config,
        torch.device("cpu"),
    )

    loss, metrics = loss_computer.compute_batch_loss(model, [task])

    expected = 0.5 * (
        torch.nn.functional.softplus(torch.tensor(0.8 - 1.0))
        + torch.nn.functional.softplus(torch.tensor(0.8 - 0.0))
    )
    assert torch.allclose(loss, expected, atol=1e-6)
    assert metrics.nodes_used == 1
