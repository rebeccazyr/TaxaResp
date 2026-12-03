#!/usr/bin/env python3
"""Prepare a blinded, stratified DBLP-20 human-evaluation data package."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REPO = Path(__file__).resolve().parents[2]
KDD = REPO
PREDICTION = REPO / "results/baselines"
SAMPLE = (
    KDD
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_500.jsonl"
)
ROLES = (
    KDD
    / "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini/stage1_task_node_role_descriptions.jsonl"
)
HISTORY_DIR = (
    KDD
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/test_history_embedding_inputs"
)
TAXARESP = (
    KDD
    / "outputs/stage2_training/hybrid_tree_clean_seed13_v6_epoch3_projected_assignment_official_topm20_table_metrics"
)
EVALUATOR = KDD / "scripts/evaluate_structured_quality_assignments.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "outputs/human_eval_dblp20",
    )
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--per-quartile", type=int, default=5)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def import_evaluator() -> Any:
    spec = importlib.util.spec_from_file_location("structured_eval", EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def successful_ids(path: Path) -> set[str]:
    return {
        str(row["paper_id"])
        for row in read_jsonl(path)
        if str(row.get("status") or "") == "success"
    }


def stratified_sample(
    eligible: Sequence[str],
    nodes_by_paper: Mapping[str, Sequence[Mapping[str, Any]]],
    tasks: Mapping[str, Mapping[str, Any]],
    seed: int,
    per_quartile: int,
) -> tuple[list[str], dict[str, int], dict[str, list[str]]]:
    ranked = sorted(eligible, key=lambda pid: (len(nodes_by_paper[pid]), pid))
    buckets: dict[str, list[str]] = {f"Q{i}": [] for i in range(1, 5)}
    for index, paper_id in enumerate(ranked):
        quartile = min(3, (4 * index) // max(1, len(ranked))) + 1
        buckets[f"Q{quartile}"].append(paper_id)

    rng = random.Random(seed)
    selected: list[str] = []
    quartile_by_paper: dict[str, int] = {}
    for quartile_name, members in buckets.items():
        if len(members) < per_quartile:
            raise ValueError(f"{quartile_name} has only {len(members)} eligible tasks")
        shuffled = list(members)
        rng.shuffle(shuffled)
        chosen: list[str] = []
        # Encourage team-size diversity without looking at any method score.
        for team_bucket in ("3", "4", "5+"):
            candidates = [
                paper_id
                for paper_id in shuffled
                if (
                    "5+"
                    if int(tasks[paper_id]["team_size"]) >= 5
                    else str(tasks[paper_id]["team_size"])
                )
                == team_bucket
                and paper_id not in chosen
            ]
            if candidates and len(chosen) < per_quartile:
                chosen.append(candidates[0])
        for paper_id in shuffled:
            if len(chosen) >= per_quartile:
                break
            if paper_id not in chosen:
                chosen.append(paper_id)
        selected.extend(chosen)
        quartile_number = int(quartile_name[1:])
        quartile_by_paper.update({paper_id: quartile_number for paper_id in chosen})

    selected.sort(
        key=lambda pid: (quartile_by_paper[pid], len(nodes_by_paper[pid]), pid)
    )
    return selected, quartile_by_paper, buckets


def connected_regions(
    nodes: Sequence[Mapping[str, Any]], node_to_owner: Mapping[str, str]
) -> list[dict[str, Any]]:
    node_ids = [str(node["node_id"]) for node in nodes]
    node_by_id = {str(node["node_id"]): node for node in nodes}
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for node in nodes:
        child = str(node["node_id"])
        for parent in node.get("tree_parent_node_ids") or []:
            parent = str(parent)
            if parent in adjacency:
                adjacency[child].add(parent)
                adjacency[parent].add(child)

    regions: list[dict[str, Any]] = []
    visited: set[str] = set()
    for start in node_ids:
        if start in visited or start not in node_to_owner:
            continue
        owner = str(node_to_owner[start])
        stack = [start]
        component: list[str] = []
        visited.add(start)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited and str(node_to_owner.get(neighbor)) == owner:
                    visited.add(neighbor)
                    stack.append(neighbor)
        component_set = set(component)
        ordered = [node_id for node_id in node_ids if node_id in component_set]
        regions.append(
            {
                "owner_id": owner,
                "node_ids": ordered,
                "node_names": [str(node_by_id[node_id]["node_name"]) for node_id in ordered],
            }
        )
    return regions


def tree_node_codes(nodes: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {
        str(node["node_id"]): f"N{index:02d}"
        for index, node in enumerate(nodes, start=1)
    }


def build_tree_text(
    nodes: Sequence[Mapping[str, Any]], node_codes: Mapping[str, str]
) -> str:
    node_by_id = {str(node["node_id"]): node for node in nodes}
    order = {str(node["node_id"]): index for index, node in enumerate(nodes)}
    children: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        node_id = str(node["node_id"])
        parents = [str(value) for value in node.get("tree_parent_node_ids") or []]
        parent = parents[0] if parents else "__root__"
        children[parent].append(node_id)
    for child_ids in children.values():
        child_ids.sort(key=lambda node_id: order[node_id])

    lines: list[str] = []

    def walk(parent: str, depth: int) -> None:
        for node_id in children.get(parent, []):
            node = node_by_id[node_id]
            role = str(node.get("role_description") or "").strip()
            direct = "direct" if bool(node.get("is_direct")) else "connector"
            lines.append(
                f"{'  ' * depth}{node_codes[node_id]} [{direct}] "
                f"{node.get('node_name', '')}: {role}"
            )
            walk(node_id, depth + 1)

    walk("__root__", 0)
    return "\n".join(lines)


def load_selected_history(
    selected_author_ids: set[str],
) -> tuple[
    dict[str, str],
    dict[str, list[str]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, float]],
]:
    names: dict[str, str] = {}
    papers_by_author: dict[str, list[str]] = defaultdict(list)
    with (HISTORY_DIR / "author_history_papers.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            author_id = str(row["author_id"])
            if author_id not in selected_author_ids:
                continue
            names[author_id] = str(row.get("author_name") or "")
            papers_by_author[author_id].append(str(row["history_paper_id"]))

    needed_papers = {
        paper_id for values in papers_by_author.values() for paper_id in values
    }
    paper_texts: dict[str, dict[str, Any]] = {}
    with (HISTORY_DIR / "history_paper_texts.jsonl").open(
        "r", encoding="utf-8"
    ) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or row.get("id"))
            if paper_id in needed_papers:
                paper_texts[paper_id] = row

    fos_by_paper: dict[str, dict[str, float]] = defaultdict(dict)
    with (HISTORY_DIR / "history_paper_fos_weights.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            paper_id = str(row["paper_id"])
            if paper_id in needed_papers:
                fos_by_paper[paper_id][str(row["fos_id"])] = float(row["weight"])

    return names, dict(papers_by_author), paper_texts, dict(fos_by_paper)


def top_evidence(
    author_id: str,
    node_ids: Sequence[str],
    papers_by_author: Mapping[str, Sequence[str]],
    paper_texts: Mapping[str, Mapping[str, Any]],
    fos_by_paper: Mapping[str, Mapping[str, float]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    node_set = set(node_ids)
    ranked = []
    for paper_id in papers_by_author.get(author_id, []):
        text = paper_texts.get(paper_id, {})
        score = sum(
            float(weight)
            for fos_id, weight in fos_by_paper.get(paper_id, {}).items()
            if fos_id in node_set
        )
        ranked.append(
            (
                score,
                int(text.get("year") or 0),
                paper_id,
                {
                    "paper_id": paper_id,
                    "title": str(text.get("title") or "Untitled"),
                    "year": int(text.get("year") or 0),
                    "abstract": str(text.get("abstract") or ""),
                    "node_overlap_score": score,
                },
            )
        )
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [item[3] for item in ranked[:limit]]


def evidence_text(rows: Sequence[Mapping[str, Any]]) -> str:
    rendered = []
    for index, row in enumerate(rows, start=1):
        abstract = " ".join(str(row.get("abstract") or "").split())
        if len(abstract) > 260:
            abstract = abstract[:257].rstrip() + "..."
        year = int(row.get("year") or 0)
        year_text = str(year) if year > 1900 else "year unavailable"
        rendered.append(
            f"{index}. ({year_text}) {row.get('title', '')}"
            + (f" — {abstract}" if abstract else "")
        )
    return "\n".join(rendered) if rendered else "No pre-task history record available."


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evaluator = import_evaluator()

    tasks_list = read_jsonl(SAMPLE)
    tasks = {str(row["paper_id"]): row for row in tasks_list}
    _, nodes_by_paper = evaluator.load_task_nodes(ROLES)

    assignment_dir = PREDICTION / "assignments"
    rarest_path = assignment_dir / "RarestFirst-dblp-large_weight-implicit-assignments.jsonl"
    vbnn_path = assignment_dir / "vBnn-dblp-native_stored100-fha-m3-assignments.jsonl"
    tntrec_path = assignment_dir / "TNTRec-dblp-native-fha-m3-assignments.jsonl"
    ptf_path = assignment_dir / "PTF-dblp-native_candidate_filtered-fha-m3-assignments.jsonl"

    rarest, _ = evaluator.load_rarest_assignments(rarest_path, nodes_by_paper)
    vbnn, _ = evaluator.load_fha_assignments(vbnn_path, nodes_by_paper)
    tntrec, _ = evaluator.load_fha_assignments(tntrec_path, nodes_by_paper)
    ptf, _ = evaluator.load_fha_assignments(ptf_path, nodes_by_paper)
    taxaresp, _ = evaluator.load_taxaresp_assignments(TAXARESP, nodes_by_paper)

    success_sets = {
        "RarestFirst": successful_ids(rarest_path),
        "vBnn + FHA": successful_ids(vbnn_path),
        "TNTRec + FHA": successful_ids(tntrec_path),
        "PTF + FHA": successful_ids(ptf_path),
        "TaxaResp": set(taxaresp),
    }
    eligible = set(tasks) & set(nodes_by_paper)
    for method_ids in success_sets.values():
        eligible &= method_ids

    selected, quartile_by_paper, quartile_buckets = stratified_sample(
        sorted(eligible), nodes_by_paper, tasks, args.seed, args.per_quartile
    )
    methods = {
        "RarestFirst": rarest,
        "vBnn + FHA": vbnn,
        "TNTRec + FHA": tntrec,
        "PTF + FHA": ptf,
        "TaxaResp": taxaresp,
    }

    selected_authors: set[str] = set()
    for paper_id in selected:
        selected_authors.update(str(value) for value in tasks[paper_id]["team_author_ids"])
        for assignments in methods.values():
            _, node_to_owner = assignments[paper_id]
            selected_authors.update(node_to_owner.values())

    names, papers_by_author, paper_texts, fos_by_paper = load_selected_history(
        selected_authors
    )

    rng = random.Random(args.seed + 1)
    task_records: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    method_key_rows: list[dict[str, Any]] = []
    expert_key_rows: list[dict[str, Any]] = []

    for task_index, paper_id in enumerate(selected, start=1):
        task_code = f"T{task_index:02d}"
        task = tasks[paper_id]
        nodes = nodes_by_paper[paper_id]
        node_codes = tree_node_codes(nodes)
        node_ids = list(node_codes)
        gold_ids = {str(value) for value in task["team_author_ids"]}

        task_author_ids = set(gold_ids)
        for assignments in methods.values():
            task_author_ids.update(assignments[paper_id][1].values())
        shuffled_authors = sorted(task_author_ids)
        rng.shuffle(shuffled_authors)
        expert_codes = {
            author_id: f"E{index:02d}"
            for index, author_id in enumerate(shuffled_authors, start=1)
        }

        for author_id in shuffled_authors:
            expert_key_rows.append(
                {
                    "task_code": task_code,
                    "paper_id": paper_id,
                    "expert_code": expert_codes[author_id],
                    "author_id": author_id,
                    "author_name": names.get(author_id, ""),
                    "historical_team_member": "Yes" if author_id in gold_ids else "No",
                }
            )

        historical_evidence_blocks = []
        for author_id in sorted(gold_ids, key=lambda value: expert_codes[value]):
            evidence = top_evidence(
                author_id,
                node_ids,
                papers_by_author,
                paper_texts,
                fos_by_paper,
            )
            historical_evidence_blocks.append(
                f"{expert_codes[author_id]}\n{evidence_text(evidence)}"
            )

        task_records.append(
            {
                "task_code": task_code,
                "paper_id": paper_id,
                "title": str(task.get("title") or ""),
                "abstract": str(task.get("abstract") or ""),
                "year": int(task.get("year") or 0),
                "venue": str(task.get("venue") or ""),
                "node_count": len(nodes),
                "team_size": int(task.get("team_size") or len(gold_ids)),
                "sampling_quartile": quartile_by_paper[paper_id],
                "tree_text": build_tree_text(nodes, node_codes),
                "historical_team_codes": ", ".join(
                    sorted(expert_codes[author_id] for author_id in gold_ids)
                ),
                "historical_team_evidence": "\n\n".join(historical_evidence_blocks),
            }
        )

        node_by_id = {str(node["node_id"]): node for node in nodes}
        for node in nodes:
            node_id = str(node["node_id"])
            parents = [str(value) for value in node.get("tree_parent_node_ids") or []]
            parent_id = parents[0] if parents else "__root__"
            boundary_rows.append(
                {
                    "task_code": task_code,
                    "node_code": node_codes[node_id],
                    "parent_code": "ROOT" if parent_id == "__root__" else node_codes[parent_id],
                    "node_name": str(node.get("node_name") or ""),
                    "role_description": str(node.get("role_description") or ""),
                    "is_direct": "Yes" if bool(node.get("is_direct")) else "No",
                    "human_cut_from_parent": "",
                    "notes": "",
                }
            )

        method_order = list(methods)
        rng.shuffle(method_order)
        code_by_method = {
            method: f"Method {chr(ord('A') + index)}"
            for index, method in enumerate(method_order)
        }
        for method in method_order:
            method_key_rows.append(
                {
                    "task_code": task_code,
                    "paper_id": paper_id,
                    "method_code": code_by_method[method],
                    "method": method,
                }
            )
            roster, node_to_owner = methods[method][paper_id]
            regions = connected_regions(nodes, node_to_owner)
            plan_lines = []
            for region_index, region in enumerate(regions, start=1):
                node_labels = [node_codes[node_id] for node_id in region["node_ids"]]
                plan_lines.append(
                    f"R{region_index}: {', '.join(node_labels)} "
                    f"({'; '.join(region['node_names'])}) -> {expert_codes[region['owner_id']]}"
                )

            nodes_by_owner: dict[str, list[str]] = defaultdict(list)
            for node_id, owner_id in node_to_owner.items():
                nodes_by_owner[str(owner_id)].append(str(node_id))
            evidence_blocks = []
            non_gt_active = 0
            for owner_id in sorted(nodes_by_owner, key=lambda value: expert_codes[value]):
                if owner_id not in gold_ids:
                    non_gt_active += 1
                assigned_node_ids = [
                    node_id for node_id in node_ids if node_id in set(nodes_by_owner[owner_id])
                ]
                assigned_node_codes = [node_codes[node_id] for node_id in assigned_node_ids]
                evidence = top_evidence(
                    owner_id,
                    assigned_node_ids,
                    papers_by_author,
                    paper_texts,
                    fos_by_paper,
                )
                evidence_blocks.append(
                    f"{expert_codes[owner_id]} | historical team member: "
                    f"{'Yes' if owner_id in gold_ids else 'No'} | nodes: "
                    f"{', '.join(assigned_node_codes)}\n{evidence_text(evidence)}"
                )

            annotation_rows.append(
                {
                    "task_code": task_code,
                    "title": str(task.get("title") or ""),
                    "method_code": code_by_method[method],
                    "region_count": len(regions),
                    "active_owner_count": len(nodes_by_owner),
                    "non_gt_active_owner_count": non_gt_active,
                    "responsibility_plan": "\n".join(plan_lines),
                    "owner_evidence": "\n\n".join(evidence_blocks),
                    "region_validity": "",
                    "assignee_suitability": "",
                    "substitute_suitability": "N/A" if non_gt_active == 0 else "",
                    "responsibility_coverage": "",
                    "notes": "",
                }
            )

    package = {
        "protocol": {
            "dataset": "DBLP 2019 test",
            "candidate_pool": "Original paper candidate pool",
            "sample_seed": args.seed,
            "sample_size": len(selected),
            "eligible_common_success_tasks": len(eligible),
            "sampling": (
                "Five tasks from each quartile of non-root task-tree node count; "
                "team-size diversity encouraged within quartile; no method score used."
            ),
            "method_blinding": "Method A-E is reshuffled independently within each task.",
            "expert_blinding": "Expert codes are randomized independently within each task.",
            "evidence": (
                "Up to three pre-task history papers per active owner, selected by exact "
                "task-node FoS overlap, then year and paper ID; the same rule is used for all methods."
            ),
        },
        "tasks": task_records,
        "annotations": sorted(
            annotation_rows, key=lambda row: (row["task_code"], row["method_code"])
        ),
        "boundaries": boundary_rows,
    }
    (args.out_dir / "annotation_data.json").write_text(
        json.dumps(package, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    write_tsv(args.out_dir / "method_unblinding_key.tsv", method_key_rows)
    write_tsv(args.out_dir / "expert_unblinding_key.tsv", expert_key_rows)

    audit = {
        "seed": args.seed,
        "canonical_tasks": len(tasks),
        "method_success_counts": {
            method: len(paper_ids) for method, paper_ids in success_sets.items()
        },
        "eligible_common_success_tasks": len(eligible),
        "quartile_eligible_counts": {
            quartile: len(values) for quartile, values in quartile_buckets.items()
        },
        "selected_tasks": [
            {
                "task_code": row["task_code"],
                "paper_id": row["paper_id"],
                "title": row["title"],
                "node_count": row["node_count"],
                "team_size": row["team_size"],
                "quartile": row["sampling_quartile"],
            }
            for row in task_records
        ],
        "annotation_rows": len(annotation_rows),
        "boundary_rows": len(boundary_rows),
        "selected_unique_experts": len(selected_authors),
        "experts_with_names": len(names),
    }
    (args.out_dir / "sampling_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
