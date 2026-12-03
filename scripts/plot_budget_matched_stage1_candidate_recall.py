#!/usr/bin/env python3
"""Plot taxonomy node-union recall against a whole-task baseline at actual budgets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None
    plt = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_paper_to_expert_mean_embedding_search import (  # noqa: E402
    build_expert_means,
    load_tasks,
    read_ids,
)
from scripts.evaluate_stage1_full_node_assignment import load_model  # noqa: E402
from scripts.evaluate_root_to_expert_mean_topk import load_root_role_ids  # noqa: E402


DEFAULT_ROLE_DIR = Path(
    "outputs/expanded_fos_role_descriptions_minimal_tree_official_test_500_v3_retrieval_gpt5mini"
)
DEFAULT_TEST_DIR = Path(
    "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5"
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-jsonl", default=str(DEFAULT_TEST_DIR / "test_500.jsonl"))
    parser.add_argument(
        "--max-papers",
        type=int,
        default=0,
        help="Evaluate only the first N tasks from sample-jsonl; 0 keeps all tasks.",
    )
    parser.add_argument(
        "--candidate-pool-sample-jsonl",
        default="",
        help=(
            "Optional full split whose team-author union defines the retrieval "
            "candidate pool. This keeps a small task subset on the original pool."
        ),
    )
    parser.add_argument(
        "--query-source",
        choices=("paper_embedding", "llm_root"),
        default="llm_root",
        help="Whole-task query representation used for the budget-matched baseline.",
    )
    parser.add_argument(
        "--projection-checkpoint",
        default="",
        help="Optional trained Stage-1 checkpoint; projects both whole-task queries and expert means.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--paper-ids-tsv",
        default="outputs/paper_to_expert_mean_embedding/test_paper_embedding_ids.tsv",
    )
    parser.add_argument(
        "--paper-embeddings",
        default="outputs/paper_to_expert_mean_embedding/test_paper_embeddings.npy",
    )
    parser.add_argument(
        "--role-descriptions-jsonl",
        default=str(DEFAULT_ROLE_DIR / "stage1_task_node_role_descriptions.jsonl"),
    )
    parser.add_argument(
        "--role-ids-tsv",
        default=str(DEFAULT_ROLE_DIR / "role_description_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--role-embeddings",
        default=str(DEFAULT_ROLE_DIR / "role_description_embeddings.npy"),
    )
    parser.add_argument(
        "--history-author-papers-tsv",
        default=str(DEFAULT_TEST_DIR / "test_history_embedding_inputs/author_history_papers.tsv"),
    )
    parser.add_argument(
        "--history-ids-tsv",
        default=str(DEFAULT_TEST_DIR / "test_history_embeddings_openai/history_paper_embedding_ids.tsv"),
    )
    parser.add_argument(
        "--history-embeddings",
        default=str(DEFAULT_TEST_DIR / "test_history_embeddings_openai/history_paper_embeddings.npy"),
    )
    parser.add_argument(
        "--node-summary-tsv",
        default=str(
            DEFAULT_ROLE_DIR.parent
            / "topm_union_minimal_tree_official_test_500_v3_retrieval_gpt5mini_weighted"
            / "minimal_tree_link"
            / "official_test"
            / "topm_union_summary.tsv"
        ),
    )
    parser.add_argument(
        "--node-per-task-tsv",
        default=str(
            DEFAULT_ROLE_DIR.parent
            / "topm_union_minimal_tree_official_test_500_v3_retrieval_gpt5mini_weighted"
            / "minimal_tree_link"
            / "official_test"
            / "topm_union_per_task.tsv"
        ),
    )
    parser.add_argument(
        "--max-budget",
        type=int,
        default=450,
        help="Ranking depth retained for strict per-task matching; must cover the largest node-union set.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Write numeric tables without rendering PNG/PDF (useful on compute environments without matplotlib).",
    )
    parser.add_argument(
        "--out-dir",
        default=(
            "outputs/stage1_candidate_recall_budget_matched_v3_gpt5mini_weighted_"
            "llm_root_official_test_500_closed_pool"
        ),
    )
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


def normalized_paper_queries(
    paper_ids_tsv: Path,
    paper_embeddings_npy: Path,
    task_ids: Sequence[str],
) -> np.ndarray:
    paper_ids = read_ids(paper_ids_tsv)
    paper_id_to_idx = {paper_id: idx for idx, paper_id in enumerate(paper_ids)}
    embeddings = np.load(paper_embeddings_npy, mmap_mode="r")
    queries: list[np.ndarray] = []
    for paper_id in task_ids:
        idx = paper_id_to_idx.get(paper_id)
        if idx is None:
            raise ValueError(f"missing whole-paper embedding for {paper_id}")
        vector = np.asarray(embeddings[idx], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError(f"zero whole-paper embedding for {paper_id}")
        queries.append(vector / norm)
    return np.vstack(queries).astype(np.float32)


def normalized_root_queries(
    role_descriptions_jsonl: Path,
    role_ids_tsv: Path,
    role_embeddings_npy: Path,
    task_ids: Sequence[str],
) -> np.ndarray:
    paper_to_root_role_id = load_root_role_ids(role_descriptions_jsonl)
    role_ids = read_ids(role_ids_tsv)
    role_id_to_idx = {role_id: idx for idx, role_id in enumerate(role_ids)}
    embeddings = np.load(role_embeddings_npy, mmap_mode="r")
    if len(role_ids) != int(embeddings.shape[0]):
        raise ValueError("root role id and embedding row counts differ")
    queries: list[np.ndarray] = []
    for paper_id in task_ids:
        role_id = paper_to_root_role_id.get(paper_id)
        idx = role_id_to_idx.get(role_id or "")
        if idx is None:
            raise ValueError(f"missing LLM root-role embedding for {paper_id}")
        vector = np.asarray(embeddings[idx], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError(f"zero LLM root-role embedding for {paper_id}")
        queries.append(vector / norm)
    return np.vstack(queries).astype(np.float32)


def whole_task_rankings(
    tasks: Mapping[str, Sequence[str]],
    queries: np.ndarray,
    history_author_papers_tsv: Path,
    history_ids_tsv: Path,
    history_embeddings_npy: Path,
    max_budget: int,
    candidate_author_ids: Sequence[str] | None = None,
    projection_model=None,
    device: torch.device | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    task_ids = list(tasks)
    candidate_authors = sorted(
        set(candidate_author_ids)
        if candidate_author_ids is not None
        else {author_id for authors in tasks.values() for author_id in authors}
    )
    expert_ids, expert_embeddings = build_expert_means(
        history_author_papers_tsv,
        history_ids_tsv,
        history_embeddings_npy,
        candidate_authors,
    )
    if projection_model is not None:
        if device is None:
            raise ValueError("projection device is required with a projection model")
        with torch.no_grad():
            query_tensor = torch.from_numpy(queries.astype(np.float32)).to(device)
            expert_tensor = torch.from_numpy(expert_embeddings.astype(np.float32)).to(device)
            queries = (
                F.normalize(projection_model.role_proj(query_tensor), dim=-1)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            expert_embeddings = (
                F.normalize(projection_model.expert_proj(expert_tensor), dim=-1)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    if int(queries.shape[0]) != len(task_ids):
        raise ValueError("whole-task query row count does not match task count")
    scores = queries @ expert_embeddings.T
    ranked_cols = np.argsort(-scores, axis=1)
    limit = min(max_budget, ranked_cols.shape[1])
    cumulative_hits = np.zeros((len(task_ids), limit), dtype=np.int32)
    total_gold = 0
    for row_idx, paper_id in enumerate(task_ids):
        gold = set(tasks[paper_id])
        total_gold += len(gold)
        ranked_is_gold = np.asarray(
            [expert_ids[int(col)] in gold for col in ranked_cols[row_idx, :limit]],
            dtype=np.int32,
        )
        cumulative_hits[row_idx] = np.cumsum(ranked_is_gold)
    return task_ids, ranked_cols[:, :limit], cumulative_hits, total_gold


def bootstrap_mean_ci(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    if len(values) == 0 or samples <= 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 1000):
        stop = min(samples, start + 1000)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = load_tasks(Path(args.sample_jsonl))
    tasks = dict(
        list(all_tasks.items())[: args.max_papers]
        if args.max_papers > 0
        else all_tasks.items()
    )
    candidate_author_ids = None
    if args.candidate_pool_sample_jsonl:
        candidate_pool_tasks = load_tasks(Path(args.candidate_pool_sample_jsonl))
        candidate_author_ids = sorted(
            {
                author_id
                for authors in candidate_pool_tasks.values()
                for author_id in authors
            }
        )
        if not candidate_author_ids:
            raise ValueError(
                f"candidate pool is empty: {args.candidate_pool_sample_jsonl}"
            )
    task_ids = list(tasks)
    if args.query_source == "llm_root":
        queries = normalized_root_queries(
            role_descriptions_jsonl=Path(args.role_descriptions_jsonl),
            role_ids_tsv=Path(args.role_ids_tsv),
            role_embeddings_npy=Path(args.role_embeddings),
            task_ids=task_ids,
        )
    else:
        queries = normalized_paper_queries(
            paper_ids_tsv=Path(args.paper_ids_tsv),
            paper_embeddings_npy=Path(args.paper_embeddings),
            task_ids=task_ids,
        )
    device = torch.device(args.device)
    projection_model = (
        load_model(Path(args.projection_checkpoint), int(queries.shape[1]), device)
        if args.projection_checkpoint
        else None
    )
    task_ids, _, cumulative_hits, total_gold = whole_task_rankings(
        tasks=tasks,
        queries=queries,
        history_author_papers_tsv=Path(args.history_author_papers_tsv),
        history_ids_tsv=Path(args.history_ids_tsv),
        history_embeddings_npy=Path(args.history_embeddings),
        max_budget=args.max_budget,
        candidate_author_ids=candidate_author_ids,
        projection_model=projection_model,
        device=device,
    )
    task_to_row = {paper_id: idx for idx, paper_id in enumerate(task_ids)}
    budgets = np.arange(1, cumulative_hits.shape[1] + 1)
    whole_micro_recall = cumulative_hits.sum(axis=0).astype(np.float64) / float(total_gold)
    curve_rows = [
        {
            "budget": int(budget),
            "total_hits": int(cumulative_hits[:, idx].sum()),
            "total_gold": total_gold,
            "micro_recall": float(whole_micro_recall[idx]),
            "micro_recall_pct": float(100.0 * whole_micro_recall[idx]),
        }
        for idx, budget in enumerate(budgets)
    ]
    write_tsv(out_dir / "whole_task_recall_by_budget.tsv", curve_rows)

    node_summary = read_tsv(Path(args.node_summary_tsv))
    node_points = [
        {
            "m": int(row["m"]),
            "avg_budget": float(row["avg_pred_size"]),
            "micro_recall": float(row["micro_recall"]),
            "micro_recall_pct": 100.0 * float(row["micro_recall"]),
            "total_hits": int(row["total_hits"]),
            "total_gold": int(row["total_gold"]),
        }
        for row in node_summary
    ]
    write_tsv(out_dir / "node_union_points_actual_budget.tsv", node_points)

    per_task_rows = read_tsv(Path(args.node_per_task_tsv))
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in per_task_rows:
        grouped.setdefault(int(row["m"]), []).append(row)

    paired_rows: list[dict[str, object]] = []
    for m in sorted(grouped):
        node_hits_total = 0
        baseline_hits_total = 0
        gold_total = 0
        budget_total = 0
        paired_differences: list[float] = []
        for row in grouped[m]:
            paper_id = row["paper_id"]
            task_idx = task_to_row[paper_id]
            budget = int(row["pred_size"])
            gold_size = int(row["gold_size"])
            node_hits = int(row["hits"])
            capped_budget = min(max(1, budget), cumulative_hits.shape[1])
            baseline_hits = int(cumulative_hits[task_idx, capped_budget - 1])
            node_hits_total += node_hits
            baseline_hits_total += baseline_hits
            gold_total += gold_size
            budget_total += budget
            paired_differences.append((node_hits - baseline_hits) / gold_size)
        differences = np.asarray(paired_differences, dtype=np.float64)
        ci_low, ci_high = bootstrap_mean_ci(
            differences,
            samples=args.bootstrap_samples,
            seed=args.seed + m,
        )
        paired_rows.append(
            {
                "m": m,
                "papers": len(grouped[m]),
                "avg_matched_budget": budget_total / len(grouped[m]),
                "node_union_hits": node_hits_total,
                "whole_task_matched_hits": baseline_hits_total,
                "total_gold": gold_total,
                "node_union_micro_recall": node_hits_total / gold_total,
                "whole_task_matched_micro_recall": baseline_hits_total / gold_total,
                "micro_recall_difference": (node_hits_total - baseline_hits_total) / gold_total,
                "paired_macro_recall_difference": float(differences.mean()),
                "paired_macro_difference_ci95_low": ci_low,
                "paired_macro_difference_ci95_high": ci_high,
            }
        )
    write_tsv(out_dir / "paired_per_task_matched_budget.tsv", paired_rows)

    run_config = {
        "protocol": (
            "Closed-pool diagnostic. The plot shows six breakpoints only. For every task and M, "
            "the whole-task baseline uses exactly that task's node-union candidate count; each "
            "black point is the resulting aggregate recall placed at the corresponding average "
            "budget. The full integer-budget curve remains in whole_task_recall_by_budget.tsv."
        ),
        "sample_jsonl": args.sample_jsonl,
        "max_papers": args.max_papers,
        "candidate_pool_sample_jsonl": args.candidate_pool_sample_jsonl,
        "query_source": args.query_source,
        "projection_checkpoint": args.projection_checkpoint,
        "device": args.device,
        "role_descriptions_jsonl": args.role_descriptions_jsonl if args.query_source == "llm_root" else "",
        "role_ids_tsv": args.role_ids_tsv if args.query_source == "llm_root" else "",
        "role_embeddings": args.role_embeddings if args.query_source == "llm_root" else "",
        "paper_ids_tsv": args.paper_ids_tsv if args.query_source == "paper_embedding" else "",
        "paper_embeddings": args.paper_embeddings if args.query_source == "paper_embedding" else "",
        "candidate_authors": len(
            candidate_author_ids
            if candidate_author_ids is not None
            else {
                author_id
                for authors in tasks.values()
                for author_id in authors
            }
        ),
        "papers": len(tasks),
        "total_gold": total_gold,
        "max_budget": args.max_budget,
        "node_summary_tsv": args.node_summary_tsv,
        "node_per_task_tsv": args.node_per_task_tsv,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "plot_rendered": not args.skip_plot,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.skip_plot:
        print(json.dumps({"out_dir": str(out_dir), **run_config}, ensure_ascii=False, indent=2))
        return
    if plt is None:
        raise ModuleNotFoundError(
            "matplotlib is required to render the plot; rerun with --skip-plot to write numeric tables only"
        )

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    node_x = np.asarray([row["avg_budget"] for row in node_points], dtype=np.float64)
    node_y = np.asarray([row["micro_recall_pct"] for row in node_points], dtype=np.float64)
    matched_x = np.asarray([float(row["avg_matched_budget"]) for row in paired_rows], dtype=np.float64)
    matched_y = np.asarray(
        [100.0 * float(row["whole_task_matched_micro_recall"]) for row in paired_rows],
        dtype=np.float64,
    )
    ax.plot(
        matched_x,
        matched_y,
        color="#111111",
        linewidth=2.2,
        linestyle="--",
        marker="s",
        markersize=5.5,
        label=(
            (
                "Projected v3 LLM root → projected expert mean "
                "(same per-task candidate count)"
                if args.projection_checkpoint
                else "v3 LLM root → expert mean (same per-task candidate count)"
            )
            if args.query_source == "llm_root"
            else "Title + abstract → expert mean (Top-B)"
        ),
        zorder=2,
    )
    ax.plot(
        node_x,
        node_y,
        color="#d62728",
        marker="o",
        markersize=6,
        linewidth=2.2,
        label=(
            "Projected weighted v3 taxonomy node-union (actual average budget)"
            if args.projection_checkpoint
            else "Weighted v3 taxonomy node-union (actual average budget)"
        ),
        zorder=3,
    )
    for row, baseline_recall_pct in zip(node_points, matched_y):
        red_is_higher = float(row["micro_recall_pct"]) >= float(baseline_recall_pct)
        ax.annotate(
            f"M={row['m']}  {row['micro_recall_pct']:.1f}%",
            (row["avg_budget"], row["micro_recall_pct"]),
            xytext=(0, 9 if red_is_higher else -13),
            textcoords="offset points",
            ha="center",
            va="bottom" if red_is_higher else "top",
            fontsize=8,
            color="#8f1d1d",
        )
        ax.annotate(
            f"{baseline_recall_pct:.1f}%",
            (row["avg_budget"], baseline_recall_pct),
            xytext=(0, -13 if red_is_higher else 9),
            textcoords="offset points",
            ha="center",
            va="top" if red_is_higher else "bottom",
            fontsize=8,
            color="#111111",
        )

    ax.set_xscale("log", base=2)
    tick_values = [1, 2, 5, 10, 20, 50, 100, 250]
    ax.set_xticks(tick_values)
    ax.set_xticklabels([str(value) for value in tick_values])
    ax.set_xlim(float(node_x.min()) * 0.82, float(node_x.max()) * 1.08)
    lower_y = 5.0 * np.floor((min(float(node_y.min()), float(matched_y.min())) - 3.0) / 5.0)
    upper_y = 5.0 * np.ceil((max(float(node_y.max()), float(matched_y.max())) + 2.0) / 5.0)
    ax.set_ylim(max(0.0, lower_y), min(100.0, upper_y))
    ax.set_xlabel("Candidate budget B per task (log scale)")
    ax.set_ylabel("Micro recall (%)")
    ax.set_title(
        "Epoch-3 projected v3 retrieval at six matched budgets"
        if args.projection_checkpoint
        else "Weighted v3 node retrieval vs. v3 LLM-root at six matched budgets"
    )
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "budget_matched_candidate_recall.png", dpi=240)
    fig.savefig(out_dir / "budget_matched_candidate_recall.pdf")
    plt.close(fig)

    print(json.dumps({"out_dir": str(out_dir), **run_config}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
