from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_untrained_taxonomy_aggregated_expert_nodes import (
    MinimalTreeResolver,
    build_author_node_indices,
)
from src.stage1_smoke_training import (
    Stage1Paths,
    extract_author_ids,
    load_author_history_indices,
    load_author_node_history_weights_from_paper_fos,
    load_child_to_parents,
)


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_uspto_aliases_and_generic_taxonomy_edges(tmp_path: Path) -> None:
    assert extract_author_ids(
        {
            "team_inventor_ids": ["inventor-1", "inventor-2"],
            "team_members": [],
        }
    ) == ["inventor-1", "inventor-2"]
    assert extract_author_ids(
        {"team_members": [{"inventor_id": "inventor-3"}]}
    ) == ["inventor-3"]

    inventor_history = tmp_path / "inventor_history.tsv"
    write_tsv(
        inventor_history,
        ["inventor_id", "patent_id"],
        [{"inventor_id": "inventor-1", "patent_id": "patent-1"}],
    )
    assert load_author_history_indices(
        inventor_history,
        {"patent-1": 7},
    ) == {"inventor-1": [7]}

    taxonomy_edges = tmp_path / "cpc_edges.tsv"
    write_tsv(
        taxonomy_edges,
        ["child_id", "parent_id"],
        [
            {"child_id": "A01B1/00", "parent_id": "cpc::subclass::A01B"},
            {
                "child_id": "cpc::subclass::A01B",
                "parent_id": "cpc::class::A01",
            },
        ],
    )
    assert load_child_to_parents(taxonomy_edges) == {
        "A01B1/00": {"cpc::subclass::A01B"},
        "cpc::subclass::A01B": {"cpc::class::A01"},
    }


@pytest.mark.parametrize(
    ("node_weight_mode", "expected_connector_weight"),
    [
        ("unweighted", 1.0),
        ("weighted", 1.0),
        ("max_weighted", 0.6),
    ],
)
def test_minimal_tree_connector_weight_aggregation(
    tmp_path: Path,
    node_weight_mode: str,
    expected_connector_weight: float,
) -> None:
    author_papers = tmp_path / "author_papers.tsv"
    paper_fos_weights = tmp_path / "paper_fos_weights.tsv"
    taxonomy_edges = tmp_path / "taxonomy.nt"

    write_tsv(
        author_papers,
        ["author_id", "history_paper_id"],
        [{"author_id": "expert-1", "history_paper_id": "paper-1"}],
    )
    write_tsv(
        paper_fos_weights,
        ["paper_id", "fos_id", "weight"],
        [
            {"paper_id": "paper-1", "fos_id": "1", "weight": 0.6},
            {"paper_id": "paper-1", "fos_id": "2", "weight": 0.4},
        ],
    )
    taxonomy_edges.write_text(
        "</entity/1> </entity/3>\n</entity/2> </entity/3>\n",
        encoding="utf-8",
    )

    result = load_author_node_history_weights_from_paper_fos(
        author_papers_tsv=author_papers,
        history_id_to_idx={"paper-1": 0},
        paper_fos_weights_tsv=paper_fos_weights,
        node_link_mode="minimal_tree",
        node_weight_mode=node_weight_mode,
        taxonomy_edges=taxonomy_edges,
        needed_node_ids={"1", "2", "3"},
    )

    assert result["expert-1"]["1"] == [(0, pytest.approx(0.6 if node_weight_mode != "unweighted" else 1.0))]
    assert result["expert-1"]["2"] == [(0, pytest.approx(0.4 if node_weight_mode != "unweighted" else 1.0))]
    assert result["expert-1"]["3"] == [(0, pytest.approx(expected_connector_weight))]


@pytest.mark.parametrize(
    ("node_weight_mode", "expected_connector_weight"),
    [
        ("weighted", 1.0),
        ("max_weighted", 0.6),
    ],
)
def test_untrained_evaluator_matches_connector_weight_mode(
    tmp_path: Path,
    node_weight_mode: str,
    expected_connector_weight: float,
) -> None:
    author_papers = tmp_path / "author_papers.tsv"
    paper_fos_weights = tmp_path / "paper_fos_weights.tsv"
    placeholder = tmp_path / "placeholder"
    write_tsv(
        author_papers,
        ["author_id", "history_paper_id"],
        [{"author_id": "expert-1", "history_paper_id": "paper-1"}],
    )
    write_tsv(
        paper_fos_weights,
        ["paper_id", "fos_id", "weight"],
        [
            {"paper_id": "paper-1", "fos_id": "1", "weight": 0.6},
            {"paper_id": "paper-1", "fos_id": "2", "weight": 0.4},
        ],
    )
    paths = Stage1Paths(
        sample_jsonl=placeholder,
        role_descriptions_jsonl=placeholder,
        role_ids_tsv=placeholder,
        role_embeddings_npy=placeholder,
        history_author_papers_tsv=author_papers,
        history_ids_tsv=placeholder,
        history_embeddings_npy=placeholder,
        history_paper_fos_weights_tsv=paper_fos_weights,
        expert_profile_dir=placeholder,
        fos_map_tsv=placeholder,
    )

    node_to_author_indices, _ = build_author_node_indices(
        paths=paths,
        history_id_to_idx={"paper-1": 0},
        candidate_author_ids={"expert-1"},
        needed_node_ids={"1", "2", "3"},
        link_mode="minimal_tree",
        node_weight_mode=node_weight_mode,
        ancestor_resolver=MinimalTreeResolver({"1": {"3"}, "2": {"3"}}),
    )

    assert node_to_author_indices["3"]["expert-1"][0] == pytest.approx(expected_connector_weight)
