#!/usr/bin/env python3
"""Summarize where brute-force Oracle cuts occur in minimal taxonomy trees."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Iterable, Mapping, Sequence


DEFAULT_LABELS = Path(
    "outputs/bruteforce_teacher_labels/"
    "minimal_tree_train_5000_gpt5mini_untrained/edge_labels.tsv"
)
DEFAULT_ROLES = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_train_5000_"
    "v3_retrieval_gpt5mini/stage1_task_node_role_descriptions.jsonl"
)
DEFAULT_OUT = Path(
    "outputs/oracle_cut_position_distribution/"
    "minimal_tree_train5000_gpt5mini_untrained"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-labels-tsv", default=str(DEFAULT_LABELS))
    parser.add_argument("--role-descriptions-jsonl", default=str(DEFAULT_ROLES))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_role_metadata(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    metadata: dict[tuple[str, str], dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or "")
            node_id = str(row.get("node_id") or "")
            if paper_id and node_id:
                metadata[(paper_id, node_id)] = {
                    "is_root": bool(row.get("is_root")),
                    "is_direct": bool(row.get("is_direct")),
                    "subtree_scope": str(row.get("subtree_scope") or "unknown"),
                    "ancestor_depth": int(row.get("ancestor_depth") or 0),
                }
    return metadata


def fraction_label(value: float) -> str:
    if value <= 0.25:
        return "(0.00,0.25]"
    if value <= 0.50:
        return "(0.25,0.50]"
    if value <= 0.75:
        return "(0.50,0.75]"
    return "(0.75,1.00]"


def subtree_size_label(size: int) -> str:
    if size == 1:
        return "1"
    if size == 2:
        return "2"
    if size <= 4:
        return "3-4"
    if size <= 8:
        return "5-8"
    if size <= 16:
        return "9-16"
    return "17+"


def node_kind(node_id: str, metadata: Mapping[str, object]) -> str:
    if node_id == "__root__" or bool(metadata.get("is_root")):
        return "root"
    return "direct" if bool(metadata.get("is_direct")) else "connector"


def aggregate_rows(
    edge_features: Iterable[Mapping[str, object]],
    key: str,
    sort_order: Mapping[str, int] | None = None,
) -> list[dict[str, object]]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in edge_features:
        label = str(row[key])
        counts[label][0] += 1
        counts[label][1] += int(row["label_cut"])
    total_edges = sum(values[0] for values in counts.values())
    total_cuts = sum(values[1] for values in counts.values())
    result = []
    for label, (edges, cuts) in counts.items():
        result.append(
            {
                key: label,
                "all_edges": edges,
                "oracle_cut_edges": cuts,
                "share_of_all_edges": edges / total_edges if total_edges else 0.0,
                "share_of_oracle_cuts": cuts / total_cuts if total_cuts else 0.0,
                "oracle_cut_rate_at_position": cuts / edges if edges else 0.0,
            }
        )
    if sort_order is not None:
        result.sort(key=lambda row: sort_order.get(str(row[key]), len(sort_order)))
    else:
        try:
            result.sort(key=lambda row: int(str(row[key])))
        except ValueError:
            result.sort(key=lambda row: (-int(row["oracle_cut_edges"]), str(row[key])))
    return result


def main() -> None:
    args = parse_args()
    labels_path = Path(args.edge_labels_tsv)
    roles_path = Path(args.role_descriptions_jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_rows = read_tsv(labels_path)
    role_metadata = load_role_metadata(roles_path)
    rows_by_paper: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in label_rows:
        rows_by_paper[str(row["paper_id"])].append(row)

    skipped_papers = {
        paper_id
        for paper_id, rows in rows_by_paper.items()
        if any(str(row.get("skip_reason") or "").strip() for row in rows)
    }
    valid_rows_by_paper = {
        paper_id: rows
        for paper_id, rows in rows_by_paper.items()
        if paper_id not in skipped_papers
    }

    edge_features: list[dict[str, object]] = []
    per_paper_rows: list[dict[str, object]] = []
    taxonomy_edge_counts: dict[tuple[str, str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    missing_role_metadata = 0

    for paper_id, rows in valid_rows_by_paper.items():
        children: dict[str, list[str]] = defaultdict(list)
        parent_of: dict[str, str] = {}
        nodes: set[str] = set()
        for row in rows:
            parent = str(row["parent_node_id"])
            child = str(row["child_node_id"])
            children[parent].append(child)
            parent_of[child] = parent
            nodes.update((parent, child))

        roots = sorted(node for node in nodes if node not in parent_of)
        root = "__root__" if "__root__" in nodes else roots[0]
        depths = {root: 0}
        queue: deque[str] = deque([root])
        while queue:
            parent = queue.popleft()
            for child in children.get(parent, []):
                if child not in depths:
                    depths[child] = depths[parent] + 1
                    queue.append(child)
        if len(depths) != len(nodes):
            raise ValueError(f"tree traversal did not reach every node for paper {paper_id}")

        subtree_sizes = {node: 1 for node in nodes}
        for node in sorted(nodes, key=lambda value: depths[value], reverse=True):
            parent = parent_of.get(node)
            if parent is not None:
                subtree_sizes[parent] += subtree_sizes[node]

        tree_height = max(depths.values())
        cut_depths: list[int] = []
        cut_leaf_count = 0
        for row in rows:
            parent = str(row["parent_node_id"])
            child = str(row["child_node_id"])
            label_cut = int(row["label_cut"])
            parent_meta = role_metadata.get((paper_id, parent), {})
            child_meta = role_metadata.get((paper_id, child), {})
            if parent != "__root__" and not parent_meta:
                missing_role_metadata += 1
            if not child_meta:
                missing_role_metadata += 1
            parent_kind = node_kind(parent, parent_meta)
            child_kind = node_kind(child, child_meta)
            child_depth = depths[child]
            normalized_depth = child_depth / tree_height if tree_height else 0.0
            child_is_leaf = not children.get(child)
            child_subtree_size = subtree_sizes[child]
            separated_fraction = child_subtree_size / len(nodes)
            smaller_side_fraction = min(child_subtree_size, len(nodes) - child_subtree_size) / len(nodes)
            feature_row = {
                "paper_id": paper_id,
                "parent_node_id": parent,
                "parent_node_name": row["parent_node_name"],
                "child_node_id": child,
                "child_node_name": row["child_node_name"],
                "label_cut": label_cut,
                "parent_depth": depths[parent],
                "child_depth": child_depth,
                "tree_height": tree_height,
                "normalized_child_depth": normalized_depth,
                "normalized_depth_bin": fraction_label(normalized_depth),
                "parent_kind": parent_kind,
                "child_kind": child_kind,
                "edge_kind": f"{parent_kind}->{child_kind}",
                "child_scope": str(child_meta.get("subtree_scope") or "unknown"),
                "child_taxonomy_ancestor_depth": int(child_meta.get("ancestor_depth") or 0),
                "child_is_leaf": "leaf" if child_is_leaf else "internal",
                "child_subtree_size": child_subtree_size,
                "child_subtree_size_bin": subtree_size_label(child_subtree_size),
                "separated_subtree_fraction": separated_fraction,
                "smaller_side_fraction": smaller_side_fraction,
            }
            edge_features.append(feature_row)
            taxonomy_edge_counts[
                (parent, str(row["parent_node_name"]), child, str(row["child_node_name"]))
            ][0] += 1
            taxonomy_edge_counts[
                (parent, str(row["parent_node_name"]), child, str(row["child_node_name"]))
            ][1] += label_cut
            if label_cut:
                cut_depths.append(child_depth)
                cut_leaf_count += int(child_is_leaf)

        per_paper_rows.append(
            {
                "paper_id": paper_id,
                "tree_nodes": len(nodes),
                "tree_edges": len(rows),
                "tree_height": tree_height,
                "oracle_cut_count": sum(int(row["label_cut"]) for row in rows),
                "mean_oracle_cut_child_depth": sum(cut_depths) / len(cut_depths) if cut_depths else 0.0,
                "min_oracle_cut_child_depth": min(cut_depths) if cut_depths else 0,
                "max_oracle_cut_child_depth": max(cut_depths) if cut_depths else 0,
                "oracle_leaf_cut_count": cut_leaf_count,
            }
        )

    depth_rows = aggregate_rows(edge_features, "child_depth")
    normalized_rows = aggregate_rows(
        edge_features,
        "normalized_depth_bin",
        {
            "(0.00,0.25]": 0,
            "(0.25,0.50]": 1,
            "(0.50,0.75]": 2,
            "(0.75,1.00]": 3,
        },
    )
    edge_kind_rows = aggregate_rows(
        edge_features,
        "edge_kind",
        {
            "root->connector": 0,
            "root->direct": 1,
            "connector->connector": 2,
            "connector->direct": 3,
            "direct->connector": 4,
            "direct->direct": 5,
        },
    )
    leaf_rows = aggregate_rows(
        edge_features,
        "child_is_leaf",
        {"internal": 0, "leaf": 1},
    )
    subtree_rows = aggregate_rows(
        edge_features,
        "child_subtree_size_bin",
        {"1": 0, "2": 1, "3-4": 2, "5-8": 3, "9-16": 4, "17+": 5},
    )
    scope_rows = aggregate_rows(edge_features, "child_scope")

    taxonomy_rows = []
    for (parent_id, parent_name, child_id, child_name), (edges, cuts) in taxonomy_edge_counts.items():
        taxonomy_rows.append(
            {
                "parent_node_id": parent_id,
                "parent_node_name": parent_name,
                "child_node_id": child_id,
                "child_node_name": child_name,
                "all_edge_occurrences": edges,
                "oracle_cut_occurrences": cuts,
                "oracle_cut_rate": cuts / edges if edges else 0.0,
            }
        )
    taxonomy_rows.sort(
        key=lambda row: (-int(row["oracle_cut_occurrences"]), -float(row["oracle_cut_rate"]), str(row["child_node_name"]))
    )

    total_edges = len(edge_features)
    total_cuts = sum(int(row["label_cut"]) for row in edge_features)
    cut_rows = [row for row in edge_features if int(row["label_cut"])]
    cut_depth_values = sorted(int(row["child_depth"]) for row in cut_rows)
    cut_subtree_sizes = sorted(int(row["child_subtree_size"]) for row in cut_rows)
    cut_rows_by_paper: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in cut_rows:
        cut_rows_by_paper[str(row["paper_id"])].append(row)

    def median(values: Sequence[int]) -> float:
        if not values:
            return 0.0
        middle = len(values) // 2
        if len(values) % 2:
            return float(values[middle])
        return (values[middle - 1] + values[middle]) / 2.0

    papers_with_root_cut = sum(
        any(int(row["child_depth"]) == 1 for row in rows)
        for rows in cut_rows_by_paper.values()
    )
    papers_with_leaf_cut = sum(
        any(row["child_is_leaf"] == "leaf" for row in rows)
        for rows in cut_rows_by_paper.values()
    )
    papers_with_all_leaf_cuts = sum(
        all(row["child_is_leaf"] == "leaf" for row in rows)
        for rows in cut_rows_by_paper.values()
    )
    summary = {
        "edge_labels_tsv": str(labels_path),
        "role_descriptions_jsonl": str(roles_path),
        "papers_in_label_file": len(rows_by_paper),
        "valid_papers": len(valid_rows_by_paper),
        "skipped_papers": len(skipped_papers),
        "valid_edges": total_edges,
        "oracle_cut_edges": total_cuts,
        "overall_oracle_cut_rate": total_cuts / total_edges if total_edges else 0.0,
        "mean_cuts_per_valid_paper": total_cuts / len(valid_rows_by_paper) if valid_rows_by_paper else 0.0,
        "root_edge_cut_share": (
            sum(int(row["label_cut"]) for row in edge_features if int(row["child_depth"]) == 1) / total_cuts
            if total_cuts
            else 0.0
        ),
        "leaf_edge_cut_share": (
            sum(int(row["label_cut"]) for row in edge_features if row["child_is_leaf"] == "leaf") / total_cuts
            if total_cuts
            else 0.0
        ),
        "mean_cut_child_depth": (
            sum(int(row["child_depth"]) for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "median_cut_child_depth": median(cut_depth_values),
        "cut_share_at_child_depth_le_2": (
            sum(int(row["child_depth"]) <= 2 for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "cut_share_at_child_depth_le_3": (
            sum(int(row["child_depth"]) <= 3 for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "mean_cut_normalized_depth": (
            sum(float(row["normalized_child_depth"]) for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "mean_cut_child_subtree_size": (
            sum(int(row["child_subtree_size"]) for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "median_cut_child_subtree_size": median(cut_subtree_sizes),
        "cut_share_isolating_at_most_2_nodes": (
            sum(int(row["child_subtree_size"]) <= 2 for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "cut_share_isolating_at_most_4_nodes": (
            sum(int(row["child_subtree_size"]) <= 4 for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "mean_cut_smaller_side_fraction": (
            sum(float(row["smaller_side_fraction"]) for row in cut_rows) / total_cuts if total_cuts else 0.0
        ),
        "papers_with_at_least_one_root_edge_cut": papers_with_root_cut,
        "paper_share_with_at_least_one_root_edge_cut": (
            papers_with_root_cut / len(valid_rows_by_paper) if valid_rows_by_paper else 0.0
        ),
        "papers_with_at_least_one_leaf_edge_cut": papers_with_leaf_cut,
        "paper_share_with_at_least_one_leaf_edge_cut": (
            papers_with_leaf_cut / len(valid_rows_by_paper) if valid_rows_by_paper else 0.0
        ),
        "papers_with_all_cuts_at_leaf_edges": papers_with_all_leaf_cuts,
        "paper_share_with_all_cuts_at_leaf_edges": (
            papers_with_all_leaf_cuts / len(valid_rows_by_paper) if valid_rows_by_paper else 0.0
        ),
        "missing_role_metadata_references": missing_role_metadata,
    }

    write_tsv(out_dir / "by_child_depth.tsv", depth_rows)
    write_tsv(out_dir / "by_normalized_depth_bin.tsv", normalized_rows)
    write_tsv(out_dir / "by_edge_kind.tsv", edge_kind_rows)
    write_tsv(out_dir / "by_child_leaf_status.tsv", leaf_rows)
    write_tsv(out_dir / "by_child_subtree_size.tsv", subtree_rows)
    write_tsv(out_dir / "by_child_scope.tsv", scope_rows)
    write_tsv(out_dir / "by_taxonomy_edge.tsv", taxonomy_rows)
    write_tsv(out_dir / "per_paper.tsv", per_paper_rows)
    write_tsv(out_dir / "edge_features.tsv", edge_features)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
