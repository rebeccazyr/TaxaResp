#!/usr/bin/env python3
"""Create blinded, evidence-based pilot ratings for the DBLP-20 workbook.

The script intentionally scores Method A-E without reading the method key.  It
uses only the task tree, the displayed pre-task history, and the historical-team
flag that the workbook exposes to a human annotator.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


REPO = Path(__file__).resolve().parents[2]
KDD = REPO
OUT_DIR = REPO / "outputs/human_eval_dblp20"
ROLES = (
    KDD
    / "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
    / "stage1_task_node_role_descriptions.jsonl"
)
HISTORY_DIR = (
    KDD
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
    / "test_history_embedding_inputs"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation-data",
        type=Path,
        default=OUT_DIR / "annotation_data.json",
    )
    parser.add_argument(
        "--expert-key",
        type=Path,
        default=OUT_DIR / "expert_unblinding_key.tsv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_DIR / "pilot_scores.json",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_nodes(selected_papers: set[str]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(ROLES):
        paper_id = str(row["paper_id"])
        if paper_id in selected_papers and not bool(row.get("is_root")):
            rows[paper_id].append(row)
    return dict(rows)


def load_expert_key(path: Path) -> tuple[dict[tuple[str, str], str], set[tuple[str, str]]]:
    author_by_code: dict[tuple[str, str], str] = {}
    historical: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (str(row["task_code"]), str(row["expert_code"]))
            author_by_code[key] = str(row["author_id"])
            if str(row["historical_team_member"]) == "Yes":
                historical.add(key)
    return author_by_code, historical


def load_history(selected_authors: set[str]) -> tuple[
    dict[str, list[str]], dict[str, dict[str, Any]], dict[str, dict[str, float]]
]:
    papers_by_author: dict[str, list[str]] = defaultdict(list)
    with (HISTORY_DIR / "author_history_papers.tsv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            author_id = str(row["author_id"])
            if author_id in selected_authors:
                papers_by_author[author_id].append(str(row["history_paper_id"]))

    needed_papers = {
        paper_id for paper_ids in papers_by_author.values() for paper_id in paper_ids
    }

    paper_texts: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(HISTORY_DIR / "history_paper_texts.jsonl"):
        paper_id = str(row.get("paper_id") or row.get("id"))
        if paper_id in needed_papers:
            paper_texts[paper_id] = row

    fos_by_paper: dict[str, dict[str, float]] = defaultdict(dict)
    with (HISTORY_DIR / "history_paper_fos_weights.tsv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            paper_id = str(row["paper_id"])
            if paper_id in needed_papers:
                fos_by_paper[paper_id][str(row["fos_id"])] = float(row["weight"])
    return dict(papers_by_author), paper_texts, dict(fos_by_paper)


PLAN_RE = re.compile(
    r"^R\d+:\s+((?:N\d+(?:,\s*)?)+)\s+\(.*\)\s+->\s+(E\d+)$"
)


def parse_plan(plan: str) -> tuple[dict[str, str], list[list[str]]]:
    node_to_owner: dict[str, str] = {}
    regions: list[list[str]] = []
    for line in plan.splitlines():
        match = PLAN_RE.match(line.strip())
        if not match:
            raise ValueError(f"Cannot parse responsibility-plan line: {line!r}")
        node_codes = [value.strip() for value in match.group(1).split(",")]
        owner_code = match.group(2)
        regions.append(node_codes)
        for node_code in node_codes:
            if node_code in node_to_owner:
                raise ValueError(f"Node repeated in plan: {node_code}")
            node_to_owner[node_code] = owner_code
    return node_to_owner, regions


def build_text(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "")
    abstract = str(row.get("abstract") or "")
    return f"{title}. {abstract}".strip()


def make_vectorizer(texts: list[str]):
    word = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
        max_features=50000,
    )
    word_x = word.fit_transform(texts)
    char_x = char.fit_transform(texts)
    return hstack([word_x, char_x], format="csr")


def main() -> None:
    args = parse_args()
    package = json.loads(args.annotation_data.read_text(encoding="utf-8"))
    tasks = {row["task_code"]: row for row in package["tasks"]}
    paper_by_task = {row["task_code"]: str(row["paper_id"]) for row in package["tasks"]}
    nodes_by_paper = load_nodes(set(paper_by_task.values()))
    author_by_code, historical_codes = load_expert_key(args.expert_key)
    papers_by_author, paper_texts, fos_by_paper = load_history(
        set(author_by_code.values())
    )

    node_by_task_code: dict[tuple[str, str], dict[str, Any]] = {}
    parent_code: dict[tuple[str, str], str] = {}
    for task_code, paper_id in paper_by_task.items():
        nodes = nodes_by_paper[paper_id]
        code_by_node = {
            str(node["node_id"]): f"N{index:02d}"
            for index, node in enumerate(nodes, start=1)
        }
        for index, node in enumerate(nodes, start=1):
            code = f"N{index:02d}"
            node_by_task_code[(task_code, code)] = node
            parents = [str(value) for value in node.get("tree_parent_node_ids") or []]
            parent = parents[0] if parents else "__root__"
            parent_code[(task_code, code)] = (
                "ROOT" if parent == "__root__" else code_by_node[parent]
            )

    # Build one shared semantic space so every row is scored on the same scale.
    doc_keys: list[tuple[str, str]] = []
    doc_texts: list[str] = []
    for (task_code, node_code), node in node_by_task_code.items():
        doc_keys.append(("node", f"{task_code}:{node_code}"))
        doc_texts.append(
            f"{node.get('node_name', '')}. {node.get('role_description', '')}. "
            + " ".join(str(value) for value in node.get("key_capabilities") or [])
        )
    for paper_id, row in paper_texts.items():
        doc_keys.append(("history", paper_id))
        doc_texts.append(build_text(row))
    matrix = make_vectorizer(doc_texts)
    row_by_key = {key: index for index, key in enumerate(doc_keys)}

    def node_history_quality(task_code: str, node_code: str, author_id: str) -> tuple[float, bool]:
        node = node_by_task_code[(task_code, node_code)]
        node_id = str(node["node_id"])
        history_ids = papers_by_author.get(author_id, [])
        if not history_ids:
            return 0.0, False
        exact = max(
            (float(fos_by_paper.get(pid, {}).get(node_id, 0.0)) for pid in history_ids),
            default=0.0,
        )
        node_row = row_by_key[("node", f"{task_code}:{node_code}")]
        history_rows = [
            row_by_key[("history", pid)]
            for pid in history_ids
            if ("history", pid) in row_by_key
        ]
        semantic = 0.0
        if history_rows:
            semantic = float(
                cosine_similarity(matrix[node_row], matrix[history_rows]).max()
            )
        # Exact taxonomy overlap is strong evidence; text similarity catches
        # semantically close records whose FoS label differs.
        quality = min(1.0, 0.68 * min(1.0, exact) + 0.32 * min(1.0, semantic / 0.42))
        return quality, exact > 0

    results: list[dict[str, Any]] = []
    for annotation in package["annotations"]:
        task_code = str(annotation["task_code"])
        method_code = str(annotation["method_code"])
        node_to_owner, regions = parse_plan(str(annotation["responsibility_plan"]))
        task_node_codes = sorted(
            code for (tc, code) in node_by_task_code if tc == task_code
        )
        if set(node_to_owner) != set(task_node_codes):
            raise ValueError(f"Plan coverage mismatch for {task_code} {method_code}")

        quality_by_node: dict[str, float] = {}
        exact_by_node: dict[str, bool] = {}
        for node_code, owner_code in node_to_owner.items():
            author_id = author_by_code[(task_code, owner_code)]
            quality, exact = node_history_quality(task_code, node_code, author_id)
            quality_by_node[node_code] = quality
            exact_by_node[node_code] = exact

        # Region validity: all displayed regions are connected by construction.
        # We still distinguish sensible semantic boundaries from over-merging or
        # excessive fragmentation by comparing within-region and cut-edge text
        # similarities in the task-specific tree.
        edge_records: list[tuple[float, bool]] = []
        for child in task_node_codes:
            parent = parent_code[(task_code, child)]
            if parent == "ROOT":
                continue
            child_row = row_by_key[("node", f"{task_code}:{child}")]
            parent_row = row_by_key[("node", f"{task_code}:{parent}")]
            similarity = float(cosine_similarity(matrix[child_row], matrix[parent_row])[0, 0])
            same_region = node_to_owner[child] == node_to_owner[parent]
            edge_records.append((similarity, same_region))
        kept = [value for value, same in edge_records if same]
        cut = [value for value, same in edge_records if not same]
        all_edge = [value for value, _ in edge_records]
        median_edge = float(np.median(all_edge)) if all_edge else 0.0
        boundary_agreement = float(
            np.mean(
                [
                    (same and value >= median_edge) or ((not same) and value < median_edge)
                    for value, same in edge_records
                ]
            )
        ) if edge_records else 1.0
        fragmentation = len(regions) / max(1, len(task_node_codes))
        if boundary_agreement >= 0.58 and 0.12 <= fragmentation <= 0.78:
            region_score = 2
        elif boundary_agreement >= 0.25:
            region_score = 1
        else:
            region_score = 0
        if len(task_node_codes) >= 6 and fragmentation >= 0.86:
            region_score = min(region_score, 1)
        if len(regions) == 1 and len(task_node_codes) >= 6 and np.mean(all_edge or [0]) < 0.34:
            region_score = min(region_score, 1)

        qualities = list(quality_by_node.values())
        mean_quality = float(np.mean(qualities))
        strong_fraction = float(np.mean([value >= 0.52 for value in qualities]))
        exact_fraction = float(np.mean(list(exact_by_node.values())))
        if exact_fraction >= 0.75 and mean_quality >= 0.32:
            assignee_score = 2
        elif exact_fraction >= 0.35 or mean_quality >= 0.20:
            assignee_score = 1
        else:
            assignee_score = 0

        nonhistorical_nodes = [
            node_code
            for node_code, owner_code in node_to_owner.items()
            if (task_code, owner_code) not in historical_codes
        ]
        if nonhistorical_nodes:
            substitute_mean = float(
                np.mean([quality_by_node[node_code] for node_code in nonhistorical_nodes])
            )
            substitute_strong = float(
                np.mean([quality_by_node[node_code] >= 0.52 for node_code in nonhistorical_nodes])
            )
            substitute_exact = float(
                np.mean([exact_by_node[node_code] for node_code in nonhistorical_nodes])
            )
            if substitute_exact >= 0.75 and substitute_mean >= 0.34:
                substitute_score: int | str = 2
            elif substitute_exact >= 0.35 or substitute_mean >= 0.20:
                substitute_score = 1
            else:
                substitute_score = 0
        else:
            substitute_mean = 1.0
            substitute_strong = 1.0
            substitute_exact = 1.0
            substitute_score = "N/A"

        coverage_fraction = float(np.mean([value >= 0.34 for value in qualities]))
        if exact_fraction >= 0.75 and mean_quality >= 0.32 and region_score >= 1:
            coverage_score = 2
        elif exact_fraction >= 0.35 or mean_quality >= 0.20:
            coverage_score = 1
        else:
            coverage_score = 0

        exact_count = sum(exact_by_node.values())
        region_phrase = {
            2: "Regions follow the stronger semantic links in the task tree",
            1: "Regions are connected but some boundaries look broad or fragmented",
            0: "Several region boundaries conflict with the task-tree semantics",
        }[region_score]
        evidence_phrase = (
            f"direct pre-task FoS evidence supports {exact_count}/{len(task_node_codes)} assigned nodes"
        )
        if substitute_score == "N/A":
            substitute_phrase = "all active owners are historical team members"
        else:
            substitute_phrase = (
                f"non-historical-owner evidence strength is {substitute_mean:.2f}"
            )
        note = f"Pilot: {region_phrase}; {evidence_phrase}; {substitute_phrase}."

        results.append(
            {
                "task_code": task_code,
                "method_code": method_code,
                "region_validity": region_score,
                "assignee_suitability": assignee_score,
                "substitute_suitability": substitute_score,
                "responsibility_coverage": coverage_score,
                "notes": note,
                "diagnostics": {
                    "region_count": len(regions),
                    "node_count": len(task_node_codes),
                    "boundary_agreement": round(boundary_agreement, 4),
                    "mean_assignment_evidence": round(mean_quality, 4),
                    "strong_node_fraction": round(strong_fraction, 4),
                    "exact_fos_node_fraction": round(exact_fraction, 4),
                    "coverage_fraction": round(coverage_fraction, 4),
                    "nonhistorical_evidence": round(substitute_mean, 4),
                    "nonhistorical_exact_fos_fraction": round(substitute_exact, 4),
                },
            }
        )

    payload = {
        "label": "AI-assisted pilot annotation",
        "blinding": "Scored Method A-E without reading method_unblinding_key.tsv",
        "scale": "0=poor, 1=partial/borderline, 2=good; N/A per protocol",
        "limitations": (
            "Pilot calibration only. Scores use task-tree structure and pre-task history evidence; "
            "they are not independent human judgments and must not be reported as such."
        ),
        "scores": results,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"rows={len(results)}")
    for dimension in [
        "region_validity",
        "assignee_suitability",
        "substitute_suitability",
        "responsibility_coverage",
    ]:
        counts: dict[str, int] = defaultdict(int)
        for row in results:
            counts[str(row[dimension])] += 1
        print(dimension, dict(sorted(counts.items())))
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
