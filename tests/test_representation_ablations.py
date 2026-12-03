from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bruteforce_teacher_labels_train import task_node_expert_scores
from scripts.build_concept_label_role_inputs import concept_label_row
from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (
    UntrainedTaxonomyAssigner,
)
from src.representation_ablations import (
    ROLE_EMBEDDINGS_NPY,
    ROLE_IDS_TSV,
    ROLE_JSONL,
    build_shared_whole_task_role_split,
)
from src.stage1_smoke_training import (
    Stage1LossComputer,
    Stage1Paths,
    Stage1Task,
    TrainConfig,
)


def test_concept_label_row_changes_only_role_text_and_adds_provenance() -> None:
    source = {
        "id": "p1::n1",
        "paper_id": "p1",
        "node_id": "n1",
        "node_name": "Graph Embedding",
        "role_description": "Designs a scalable graph embedding method.",
        "tree_parent_node_ids": ["root"],
    }

    result = concept_label_row(source)

    assert result["role_description"] == "Graph Embedding"
    assert result["role_text_source"] == "taxonomy_concept_label"
    assert {
        key: value
        for key, value in result.items()
        if key not in {"role_description", "role_text_source"}
    } == {
        key: value for key, value in source.items() if key != "role_description"
    }
    assert source["role_description"].startswith("Designs")


def test_global_profile_reuses_all_history_mean_for_every_node() -> None:
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a"],
        role_record_ids=["r1", "r2"],
        node_ids=["n1", "n2"],
        node_names=["N1", "N2"],
    )
    dataset = SimpleNamespace(
        expert_profile_mode="global",
        role_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
        history_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
        author_ids=["a"],
        author_history_indices={"a": [0, 1]},
        author_node_history_weights={},
        role_id_to_idx={"r1": 0, "r2": 1},
        input_dim=2,
    )
    computer = Stage1LossComputer(
        dataset,
        TrainConfig(
            projection_dim=2,
            expert_profile_mode="global",
            device="cpu",
        ),
        torch.device("cpu"),
    )

    first = computer.author_node_vector("a", "n1")
    second = computer.author_node_vector("a", "n2")

    assert np.allclose(first, [0.5, 0.5])
    assert np.array_equal(first, second)
    assert list(computer.author_node_vector_cache) == [("a", "__global__")]


def test_teacher_global_profile_uses_root_history_for_nonroot_nodes() -> None:
    task = Stage1Task(
        paper_id="p1",
        author_ids=["a"],
        role_record_ids=["r1"],
        node_ids=["n1"],
        node_names=["N1"],
    )
    assigner = SimpleNamespace(
        expert_profile_mode="global",
        history_embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
        author_root_indices={"a": {0, 1}},
        node_to_author_indices={},
        role_query=lambda _: np.asarray([1.0, 0.0], dtype=np.float32),
    )

    scores, counts = task_node_expert_scores(task, assigner)

    assert counts == {"n1": 1}
    assert np.isclose(scores[("n1", "a")], 1.0 / np.sqrt(2.0))


def test_shared_whole_task_role_changes_only_embedding_values(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    rows = [
        {
            "id": "p1::__root__",
            "paper_id": "p1",
            "node_id": "__root__",
            "node_name": "Whole paper",
            "node_weight": 1.0,
            "tree_parent_node_ids": [],
            "role_description": "Whole task one.",
        },
        {
            "id": "p1::method",
            "paper_id": "p1",
            "node_id": "method",
            "node_name": "Method design",
            "node_weight": 0.7,
            "tree_parent_node_ids": ["__root__"],
            "role_description": "Design the method.",
        },
        {
            "id": "p1::eval",
            "paper_id": "p1",
            "node_id": "eval",
            "node_name": "Evaluation",
            "node_weight": 0.3,
            "tree_parent_node_ids": ["method"],
            "role_description": "Evaluate it.",
        },
        {
            "id": "p2::__root__",
            "paper_id": "p2",
            "node_id": "__root__",
            "node_name": "Whole paper",
            "node_weight": 1.0,
            "tree_parent_node_ids": [],
            "role_description": "Whole task two.",
        },
        {
            "id": "p2::system",
            "paper_id": "p2",
            "node_id": "system",
            "node_name": "System implementation",
            "node_weight": 0.8,
            "tree_parent_node_ids": ["__root__"],
            "role_description": "Build the system.",
        },
    ]
    source_json = "".join(json.dumps(row) + "\n" for row in rows)
    (source / ROLE_JSONL).write_text(source_json, encoding="utf-8")
    (source / ROLE_IDS_TSV).write_text(
        "id\ttext_chars\n"
        + "".join(f"{row['id']}\t1\n" for row in rows),
        encoding="utf-8",
    )
    original = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.1, 0.9],
            [0.0, 1.0],
            [0.3, 0.7],
        ],
        dtype=np.float32,
    )
    np.save(source / ROLE_EMBEDDINGS_NPY, original)

    manifest = build_shared_whole_task_role_split(source, output, chunk_size=2)
    shared = np.load(output / ROLE_EMBEDDINGS_NPY)

    assert np.array_equal(shared[:3], np.repeat(original[[0]], 3, axis=0))
    assert np.array_equal(shared[3:], np.repeat(original[[3]], 2, axis=0))
    assert not np.array_equal(shared[0], shared[3])
    assert (output / ROLE_JSONL).read_bytes() == (source / ROLE_JSONL).read_bytes()
    assert (output / ROLE_IDS_TSV).read_bytes() == (source / ROLE_IDS_TSV).read_bytes()
    assert manifest["rows"] == 5
    assert manifest["tasks"] == 2
    assert manifest["nonroot_rows"] == 3
    assert manifest["source_structure_sha256"] == manifest["output_structure_sha256"]


def test_global_retrieval_build_stats_cover_required_summary_fields(
    tmp_path: Path,
) -> None:
    role_ids = tmp_path / "role_ids.tsv"
    history_ids = tmp_path / "history_ids.tsv"
    author_history = tmp_path / "author_history.tsv"
    role_embeddings = tmp_path / "role_embeddings.npy"
    history_embeddings = tmp_path / "history_embeddings.npy"
    role_ids.write_text("id\np::__root__\np::n1\n", encoding="utf-8")
    history_ids.write_text("id\nh1\nh2\nh3\n", encoding="utf-8")
    author_history.write_text(
        "author_id\thistory_paper_id\n"
        "a\th1\n"
        "a\th2\n"
        "b\th3\n",
        encoding="utf-8",
    )
    np.save(
        role_embeddings,
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    np.save(
        history_embeddings,
        np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            dtype=np.float32,
        ),
    )
    paths = Stage1Paths(
        sample_jsonl=tmp_path / "unused_sample.jsonl",
        role_descriptions_jsonl=tmp_path / "unused_roles.jsonl",
        role_ids_tsv=role_ids,
        role_embeddings_npy=role_embeddings,
        history_author_papers_tsv=author_history,
        history_ids_tsv=history_ids,
        history_embeddings_npy=history_embeddings,
    )
    task = Stage1Task(
        paper_id="p",
        author_ids=["a", "b"],
        role_record_ids=["p::__root__", "p::n1"],
        node_ids=["__root__", "n1"],
        node_names=["Whole paper", "N1"],
    )

    assigner = UntrainedTaxonomyAssigner(
        paths=paths,
        tasks=[task],
        link_mode="minimal_tree",
        node_weight_mode="max_weighted",
        ancestor_resolver=None,
        include_root_node=False,
        root_queries=None,
        candidate_author_ids=["a", "b", "c"],
        expert_profile_mode="global",
    )

    assert assigner.build_stats["authors_with_history"] == 2
    assert assigner.build_stats["needed_node_ids"] == 2
    assert assigner.build_stats["author_node_pairs"] == 4
    assert assigner.build_stats["paper_node_links_used"] == 3
