from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

from scripts.generate_stage1_task_node_role_descriptions import (
    build_expanded_prompt_grounded_ancestor_owned,
    build_expanded_prompt_grounded_balanced,
    build_pending_requests,
    build_requests,
    build_uspto_expanded_prompt_grounded_ancestor_owned,
    extract_expanded_uspto_nodes,
    extract_json_array,
    extract_uspto_nodes,
    load_cpc_labels,
    normalize_available_results,
    normalize_result,
)


def write_cpc_titles(path: Path) -> None:
    fieldnames = [
        "cpc_subclass",
        "cpc_subclass_title",
        "cpc_group",
        "cpc_group_title",
        "cpc_class",
        "cpc_class_title",
    ]
    rows = [
        {
            "cpc_subclass": "A01B",
            "cpc_subclass_title": "Soil working",
            "cpc_group": "A01B1/00",
            "cpc_group_title": "Hand tools",
            "cpc_class": "A01",
            "cpc_class_title": "Agriculture",
        },
        {
            "cpc_subclass": "A01B",
            "cpc_subclass_title": "Soil working",
            "cpc_group": "A01B3/00",
            "cpc_group_title": "Hand tools",
            "cpc_class": "A01",
            "cpc_class_title": "Agriculture",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_extract_json_array_repairs_unescaped_latex_backslashes() -> None:
    parsed = extract_json_array(
        '[{"node_id":"123","role_description":"Uses \\alpha and \\operatorname{x}."}]'
    )

    assert parsed[0]["role_description"] == r"Uses \alpha and \operatorname{x}."


def test_extract_json_array_preserves_valid_backslash_pairs_during_repair() -> None:
    parsed = extract_json_array(r'[{"text":"valid \\alpha and invalid \q"}]')

    assert parsed[0]["text"] == r"valid \alpha and invalid \q"


def test_load_cpc_labels_disambiguates_and_falls_back(tmp_path: Path) -> None:
    title_path = tmp_path / "g_cpc_title.tsv"
    write_cpc_titles(title_path)

    labels = load_cpc_labels(
        title_path,
        {"A01B1/00", "A01B3/00", "A01B9/99"},
    )

    assert labels["A01B1/00"] == "Hand tools [A01B1/00]"
    assert labels["A01B3/00"] == "Hand tools [A01B3/00]"
    assert labels["A01B9/99"] == "Soil working [A01B9/99; group title unavailable]"


def test_extract_uspto_nodes_preserves_cpc_ids_and_metadata() -> None:
    task = {
        "domain": "uspto",
        "cpc_groups": [
            {
                "section": "B",
                "class": "B01",
                "subclass": "B01D",
                "group": "B01D53/002",
                "type": "inventional",
            },
            {
                "section": "Y",
                "class": "Y02",
                "subclass": "Y02C",
                "group": "Y02C20/40",
                "type": "additional",
            },
        ],
        "fos": [
            {"name": "B01D53/002", "weight": 1.0},
            {"name": "Y02C20/40", "weight": 1.0},
        ],
    }

    nodes = extract_uspto_nodes(
        task,
        max_nodes=0,
        min_weight=0.4,
        cpc_labels={
            "B01D53/002": "Gas purification",
            "Y02C20/40": "CO2 capture",
        },
    )

    assert [node["node_id"] for node in nodes] == ["B01D53/002", "Y02C20/40"]
    assert nodes[0]["node_name"] == "Gas purification"
    assert nodes[0]["cpc_type"] == "inventional"
    assert nodes[1]["cpc_subclass"] == "Y02C"


def test_extract_expanded_uspto_nodes_adds_root_and_cpc_ancestors() -> None:
    task = {
        "domain": "uspto",
        "cpc_groups": [
            {
                "section": "B",
                "class": "B01",
                "subclass": "B01D",
                "group": "B01D53/002",
                "type": "inventional",
            },
            {
                "section": "B",
                "class": "B01",
                "subclass": "B01D",
                "group": "B01D7/02",
                "type": "inventional",
            },
        ],
        "fos": [
            {"name": "B01D53/002", "weight": 1.0},
            {"name": "B01D7/02", "weight": 1.0},
        ],
    }
    labels = {
        "B01D53/002": "Gas purification",
        "B01D7/02": "Sublimation",
    }

    nodes = extract_expanded_uspto_nodes(
        task,
        max_nodes=0,
        min_weight=0.4,
        cpc_labels=labels,
        cpc_subclass_labels={"B01D": "Separation"},
        cpc_class_labels={"B01": "Physical or chemical processes"},
        cpc_section_labels={"B": "Performing operations; transporting"},
        include_root_role=True,
        ancestor_min_covered_direct=1,
        expanded_node_policy="all_ancestors",
    )
    by_id = {node["node_id"]: node for node in nodes}

    assert by_id["__root__"]["node_name"] == "Whole patent"
    assert by_id["B01D53/002"]["is_direct"] is True
    assert by_id["B01D53/002"]["tree_parent_node_ids"] == [
        "cpc::subclass::B01D"
    ]
    assert by_id["cpc::subclass::B01D"]["tree_parent_node_ids"] == [
        "cpc::class::B01"
    ]
    assert by_id["cpc::class::B01"]["tree_parent_node_ids"] == [
        "cpc::section::B"
    ]
    assert by_id["cpc::section::B"]["tree_parent_node_ids"] == ["__root__"]
    assert by_id["cpc::subclass::B01D"]["direct_descendant_node_names"] == [
        "Gas purification",
        "Sublimation",
    ]


def test_extract_expanded_uspto_minimal_tree_keeps_only_needed_connector() -> None:
    task = {
        "domain": "uspto",
        "cpc_groups": [
            {
                "section": "B",
                "class": "B01",
                "subclass": "B01D",
                "group": "B01D53/002",
                "type": "inventional",
            },
            {
                "section": "B",
                "class": "B01",
                "subclass": "B01D",
                "group": "B01D7/02",
                "type": "inventional",
            },
        ],
    }
    nodes = extract_expanded_uspto_nodes(
        task,
        max_nodes=0,
        min_weight=0.4,
        cpc_labels={
            "B01D53/002": "Gas purification",
            "B01D7/02": "Sublimation",
        },
        cpc_subclass_labels={"B01D": "Separation"},
        cpc_class_labels={"B01": "Physical or chemical processes"},
        cpc_section_labels={"B": "Performing operations; transporting"},
        include_root_role=True,
        ancestor_min_covered_direct=1,
        expanded_node_policy="minimal_tree",
    )
    by_id = {node["node_id"]: node for node in nodes}

    assert set(by_id) == {
        "__root__",
        "B01D53/002",
        "B01D7/02",
        "cpc::subclass::B01D",
    }
    assert by_id["cpc::subclass::B01D"]["tree_parent_node_ids"] == ["__root__"]


def test_uspto_expanded_prompt_matches_dblp_ancestor_ownership_rules() -> None:
    nodes = [
        {
            "node_id": "__root__",
            "node_name": "Whole patent",
            "node_level": "root",
            "is_root": True,
            "is_direct": False,
            "tree_parent_node_ids": [],
            "direct_descendant_node_names": [],
        },
        {
            "node_id": "cpc::subclass::B01D",
            "node_name": "Separation",
            "node_level": "cpc_subclass",
            "is_root": False,
            "is_direct": False,
            "tree_parent_node_ids": ["__root__"],
            "direct_descendant_node_names": ["Gas purification"],
        },
        {
            "node_id": "B01D53/002",
            "node_name": "Gas purification",
            "node_level": "cpc_group",
            "is_root": False,
            "is_direct": True,
            "tree_parent_node_ids": ["cpc::subclass::B01D"],
            "direct_descendant_node_names": ["Gas purification"],
        },
    ]

    prompt = build_uspto_expanded_prompt_grounded_ancestor_owned(
        "patent-1",
        "Title: Gas capture\nAbstract: A separator removes carbon dioxide.",
        nodes,
        nodes,
    )

    assert prompt.startswith("You are analyzing a patent as a team-formation task.")
    assert 'covered_direct_cpc=["Gas purification"]' in prompt
    assert "closed semantic boundary" in prompt
    assert "ANCESTOR/CHILD OVERLAP IS ALLOWED" in prompt
    assert "SINGLE-DESCENDANT CONNECTORS" in prompt
    assert "whole-patent role" in prompt
    assert "inventors' historical" in prompt
    assert "patent embeddings" in prompt
    assert "key_capabilities" not in prompt


def test_uspto_requests_use_automatic_safe_chunks() -> None:
    nodes = [
        {
            "node_id": f"A01B1/{idx:02d}",
            "node_name": f"Patent facet {idx}",
            "node_level": "cpc_group",
            "node_weight": 1.0,
            "cpc_type": "inventional",
            "cpc_section": "A",
            "cpc_class": "A01",
            "cpc_subclass": "A01B",
        }
        for idx in range(17)
    ]
    task = {
        "paper_id": "patent-1",
        "title": "Test patent",
        "year": 2019,
        "author_count": 3,
        "domain": "uspto",
        "nodes": nodes,
        "_text": "Title: Test patent\nAbstract: A test mechanism.",
    }
    args = SimpleNamespace(
        nodes_per_request=0,
        node_scope="direct",
        expanded_prompt_variant="v2_boundary",
    )

    requests = build_requests(args, [task])

    assert [len(request["nodes"]) for request in requests] == [16, 1]
    assert [request["request_index"] for request in requests] == [1, 2]
    assert all(request["request_count"] == 2 for request in requests)
    assert requests[0]["nodes"][0]["node_id"] == "A01B1/00"
    assert "patent as a team-formation task" in requests[0]["prompt"]
    assert "SINGLE technical facet of this patent" in requests[0]["prompt"]
    assert "copied VERBATIM" in requests[0]["prompt"]
    assert "Do not paraphrase" in requests[0]["prompt"]
    assert "key_capabilities" not in requests[0]["prompt"]
    assert "The CPC node name may be used only" in requests[0]["prompt"]


def test_uspto_resume_groups_missing_nodes_per_task_with_complete_context() -> None:
    nodes = [
        {
            "node_id": f"A01B1/{idx:02d}",
            "node_name": f"Patent facet {idx}",
            "node_level": "cpc_group",
            "node_weight": 1.0,
            "cpc_type": "inventional",
            "cpc_section": "A",
            "cpc_class": "A01",
            "cpc_subclass": "A01B",
            "tree_parent_node_ids": ["cpc::subclass::A01B"],
        }
        for idx in range(30)
    ]
    task = {
        "paper_id": "patent-1",
        "title": "Test patent",
        "year": 2019,
        "author_count": 3,
        "domain": "uspto",
        "nodes": nodes,
        "_text": "Title: Test patent\nAbstract: A test mechanism.",
    }
    args = SimpleNamespace(
        nodes_per_request=0,
        node_scope="expanded",
        expanded_prompt_variant="grounded_ancestor_owned",
    )
    original_requests = build_requests(args, [task])
    done_ids = {node["node_id"] for node in nodes[:25]}

    pending = build_pending_requests(
        args,
        [task],
        original_requests,
        {"patent-1": done_ids},
    )

    assert len(original_requests) == 2
    assert len(pending) == 1
    assert pending[0]["request_index"] == 1
    assert pending[0]["request_count"] == 1
    assert [node["node_id"] for node in pending[0]["nodes"]] == [
        node["node_id"] for node in nodes[25:]
    ]
    assert "A01B1/00" in pending[0]["prompt"]
    assert "A01B1/24" in pending[0]["prompt"]
    assert "A01B1/29" in pending[0]["prompt"]
    assert "together contain the complete patent-local" in pending[0]["prompt"]
    assert "output TARGET node ids only" in pending[0]["prompt"]
    assert "Allowed node_id values for this response are exactly:" in pending[0]["prompt"]
    assert "Output exactly 5 objects" in pending[0]["prompt"]


def test_uspto_normalized_output_omits_key_capabilities() -> None:
    node = {
        "node_id": "A01B1/00",
        "node_name": "Hand tools",
        "node_level": "cpc_group",
        "node_weight": 1.0,
        "cpc_type": "inventional",
        "cpc_section": "A",
        "cpc_class": "A01",
        "cpc_subclass": "A01B",
    }
    paper = {"paper_id": "patent-1", "domain": "uspto"}
    raw = {
        "node_id": "A01B1/00",
        "role_description": "Facet concerning hand tools.",
        "key_capabilities": ["should be ignored"],
        "evidence_from_abstract": ["hand tools"],
    }

    normalized = normalize_result(raw, paper, [node])

    assert "key_capabilities" not in normalized


def test_uspto_normalizes_bare_cpc_connector_id() -> None:
    node = {
        "node_id": "cpc::class::Y02",
        "node_name": "Climate change mitigation technologies",
        "node_level": "cpc_class",
        "node_weight": 1.0,
    }
    paper = {"paper_id": "patent-1", "domain": "uspto"}
    raw = {
        "node_id": "Y02",
        "role_description": "Climate-change mitigation through carbon capture.",
        "evidence_from_abstract": ["carbon capture"],
    }

    normalized = normalize_result(raw, paper, [node])

    assert normalized["node_id"] == "cpc::class::Y02"


def test_partial_normalization_keeps_valid_target_roles_only() -> None:
    nodes = [
        {
            "node_id": "cpc::class::A01",
            "node_name": "Agriculture",
            "node_level": "cpc_class",
            "node_weight": 1.0,
        },
        {
            "node_id": "A01B1/00",
            "node_name": "Hand tools",
            "node_level": "cpc_group",
            "node_weight": 1.0,
        },
    ]
    paper = {"paper_id": "patent-1", "domain": "uspto"}
    results = [
        {"node_id": "__root__", "role_description": "Context-only root role."},
        {"node_id": "A01B1/00", "role_description": "Valid hand-tool role."},
        {"node_id": "A01B1/00", "role_description": "Duplicate role."},
        {"node_id": "cpc::class::A01", "role_description": ""},
    ]

    accepted_raw, normalized, ignored = normalize_available_results(
        results,
        paper,
        nodes,
    )

    assert [row["node_id"] for row in accepted_raw] == ["A01B1/00"]
    assert [row["node_id"] for row in normalized] == ["A01B1/00"]
    assert normalized[0]["role_description"] == "Valid hand-tool role."
    assert len(ignored) == 3


def test_grounded_balanced_dblp_prompt_matches_selected_schema_and_evidence_rules() -> None:
    nodes = [
        {
            "node_id": "__root__",
            "node_name": "Whole paper",
            "is_root": True,
            "is_direct": False,
            "tree_parent_node_ids": [],
            "direct_descendant_node_names": ["Network embedding"],
        },
        {
            "node_id": "123",
            "node_name": "Network embedding",
            "is_root": False,
            "is_direct": True,
            "tree_parent_node_ids": ["__root__"],
            "direct_descendant_node_names": ["Network embedding"],
        },
    ]

    prompt = build_expanded_prompt_grounded_balanced(
        "paper-1",
        "Title: Network embedding survey\nAbstract: We review graph representation methods.",
        nodes,
    )

    assert prompt.startswith("You are analyzing a research paper as a team-formation task.")
    assert "Taxonomy nodes (id | name | level):" in prompt
    assert "__root__ | Whole paper |" in prompt
    assert "The taxonomy node name may be used only" in prompt
    assert "copied VERBATIM" in prompt
    assert "key_capabilities" not in prompt
    assert "subtree_scope" not in prompt
    assert "distinctive_boundary" not in prompt

def test_grounded_ancestor_owned_prompt_exposes_closed_subtree_boundary() -> None:
    nodes = [
        {
            "node_id": "10",
            "node_name": "Computer science",
            "node_level": 0,
            "is_root": False,
            "is_direct": False,
            "tree_parent_node_ids": ["__root__"],
            "direct_descendant_node_names": ["Network embedding"],
        },
        {
            "node_id": "20",
            "node_name": "Network embedding",
            "node_level": 3,
            "is_root": False,
            "is_direct": True,
            "tree_parent_node_ids": ["10"],
            "direct_descendant_node_names": ["Network embedding"],
        },
    ]

    prompt = build_expanded_prompt_grounded_ancestor_owned(
        "paper-1",
        "Title: Network embedding survey\nAbstract: We review graph representation methods.",
        nodes,
    )

    assert 'covered_direct_fos=["Network embedding"]' in prompt
    assert "closed semantic boundary" in prompt
    assert "ANCESTOR/CHILD OVERLAP IS ALLOWED" in prompt
    assert "SINGLE-DESCENDANT CONNECTORS" in prompt
    assert "broad or noisy ancestor label" in prompt
    assert "key_capabilities" not in prompt
