#!/usr/bin/env python3
"""Build nested 10K candidate pools with controlled test-member coverage.

The construction starts from the fully GT-covered pool G.  For every removed
historical test member, it restores the exact distractor from P that was
removed when G was originally built.  The original replacement log therefore
provides a one-to-one, history-stratum-matched map between G\\P test members
and P\\G distractors.

Members already shared by P and G cannot be removed using a P\\G distractor;
they are retained at every requested coverage level.  All other test members
receive one deterministic retention rank, making the requested pools nested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Iterator, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "outputs/candidate_pool_experiment"
DEFAULT_KDD_ROOT = REPO_ROOT
DEFAULT_TEST_JSONL = (
    DEFAULT_KDD_ROOT
    / "outputs/role_test_set_2019_author_count3_jsd_l0_ge0p03186_highconf2_histge5/"
    "test_500.jsonl"
)
DEFAULT_P_DIR = DEFAULT_ROOT / "pre2019_sampled_10k"
DEFAULT_G_DIR = DEFAULT_ROOT / "gt_covered_matched_10k"
DEFAULT_P_HISTORY = DEFAULT_P_DIR / "pre19_expert_history_inputs"
DEFAULT_G_HISTORY = DEFAULT_G_DIR / "gt_cover_expert_history_inputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--p-pool", type=Path, default=DEFAULT_P_DIR / "candidate_pool.tsv")
    parser.add_argument("--g-pool", type=Path, default=DEFAULT_G_DIR / "candidate_pool.tsv")
    parser.add_argument(
        "--replacement-log",
        type=Path,
        default=DEFAULT_G_DIR / "replacement_log.tsv",
    )
    parser.add_argument("--test-jsonl", type=Path, default=DEFAULT_TEST_JSONL)
    parser.add_argument(
        "--p-author-history",
        type=Path,
        default=DEFAULT_P_HISTORY / "author_history_papers.tsv",
    )
    parser.add_argument(
        "--g-author-history",
        type=Path,
        default=DEFAULT_G_HISTORY / "author_history_papers.tsv",
    )
    parser.add_argument(
        "--p-fos-weights",
        type=Path,
        default=DEFAULT_P_HISTORY / "history_paper_fos_weights.tsv",
    )
    parser.add_argument(
        "--g-fos-weights",
        type=Path,
        default=DEFAULT_G_HISTORY / "history_paper_fos_weights.tsv",
    )
    parser.add_argument(
        "--fractions",
        default="0.30,0.50,0.70",
        help="Comma-separated unique-test-member coverage fractions.",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--skip-history-inputs",
        action="store_true",
        help="Only write memberships and audits; skip evaluator history inputs.",
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def author_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def stable_key(seed: int, namespace: str, author_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{namespace}:{author_id}".encode("utf-8")).digest()


def parse_fractions(raw: str) -> list[Decimal]:
    result: list[Decimal] = []
    for item in raw.split(","):
        try:
            value = Decimal(item.strip())
        except InvalidOperation as exc:
            raise ValueError(f"invalid coverage fraction: {item!r}") from exc
        if not Decimal("0") < value <= Decimal("1"):
            raise ValueError(f"coverage fraction must be in (0, 1]: {value}")
        result.append(value)
    if not result:
        raise ValueError("at least one coverage fraction is required")
    if len(result) != len(set(result)):
        raise ValueError("coverage fractions must be unique")
    return sorted(result)


def fraction_label(value: Decimal) -> str:
    percent = value * 100
    if percent == percent.to_integral_value():
        return f"{int(percent)}"
    return format(percent.normalize(), "f").replace(".", "p")


def load_candidate_rows(path: Path) -> dict[str, dict[str, str]]:
    rows = read_tsv(path)
    required = {"author_id", "pre2019_history_count", "history_stratum"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}")
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        author_id = str(row.get("author_id") or "").strip()
        if not author_id or author_id in result:
            raise ValueError(f"empty or duplicate author ID in {path}: {author_id!r}")
        result[author_id] = row
    return result


def load_test_teams(path: Path) -> list[tuple[str, list[str]]]:
    teams: list[tuple[str, list[str]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or row.get("id") or "").strip()
            authors = list(dict.fromkeys(str(x).strip() for x in row.get("team_author_ids") or []))
            if not paper_id or not authors or any(not value for value in authors):
                raise ValueError(f"invalid test task at {path}:{line_number}")
            teams.append((paper_id, authors))
    if not teams:
        raise ValueError(f"no test teams in {path}")
    return teams


def load_pair_map(path: Path) -> dict[str, str]:
    rows = read_tsv(path)
    result: dict[str, str] = {}
    distractors: set[str] = set()
    for row in rows:
        gt_author = str(row.get("inserted_gt_author_id") or "").strip()
        distractor = str(row.get("removed_author_id") or "").strip()
        if not gt_author or not distractor:
            raise ValueError(f"invalid replacement row in {path}")
        if gt_author in result or distractor in distractors:
            raise ValueError(f"replacement log is not one-to-one: {path}")
        result[gt_author] = distractor
        distractors.add(distractor)
    if not result:
        raise ValueError(f"empty replacement log: {path}")
    return result


def iter_author_history(paths: Sequence[Path]) -> Iterator[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"author_id", "history_paper_id"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"{path} missing columns {sorted(required)}")
            for row in reader:
                pair = (
                    str(row.get("author_id") or "").strip(),
                    str(row.get("history_paper_id") or "").strip(),
                )
                if not all(pair):
                    raise ValueError(f"invalid author-history row in {path}")
                if pair not in seen:
                    seen.add(pair)
                    yield pair


def build_shared_fos_union(
    p_path: Path,
    g_path: Path,
    p_papers: set[str],
    output_path: Path,
) -> dict[str, int]:
    """Merge P and G paper-FoS rows, taking shared papers from P once."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_rows = 0
    source_rows = 0
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer: csv.DictWriter[str] | None = None
        fields: list[str] | None = None
        for source_index, path in enumerate((p_path, g_path)):
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if not reader.fieldnames or "paper_id" not in reader.fieldnames:
                    raise ValueError(f"missing paper_id in {path}")
                if fields is None:
                    fields = list(reader.fieldnames)
                    writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t")
                    writer.writeheader()
                elif list(reader.fieldnames) != fields:
                    raise ValueError(f"FoS schemas differ: {p_path} vs {g_path}")
                assert writer is not None
                for row in reader:
                    source_rows += 1
                    paper_id = str(row.get("paper_id") or "").strip()
                    if source_index == 1 and paper_id in p_papers:
                        continue
                    writer.writerow(row)
                    output_rows += 1
    return {"source_rows": source_rows, "union_rows": output_rows}


def prepare_history_inputs(
    args: argparse.Namespace,
    pools: dict[str, set[str]],
    output_root: Path,
) -> dict[str, object]:
    memberships: dict[str, list[str]] = defaultdict(list)
    for label, authors in pools.items():
        for author_id in authors:
            memberships[author_id].append(label)

    writers: dict[str, tuple[object, csv.writer]] = {}
    history_counts: dict[str, Counter[str]] = {label: Counter() for label in pools}
    paper_sets: dict[str, set[str]] = {label: set() for label in pools}
    try:
        for label in pools:
            path = output_root / label / "expert_history_inputs/author_history_papers.tsv"
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("w", encoding="utf-8", newline="")
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["author_id", "history_paper_id"])
            writers[label] = (handle, writer)

        p_papers: set[str] = set()
        union_papers: set[str] = set()
        for pair in iter_author_history((args.p_author_history, args.g_author_history)):
            author_id, paper_id = pair
            union_papers.add(paper_id)
            for label in memberships.get(author_id, []):
                writers[label][1].writerow([author_id, paper_id])
                history_counts[label][author_id] += 1
                paper_sets[label].add(paper_id)

        with args.p_author_history.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                paper_id = str(row.get("history_paper_id") or "").strip()
                if paper_id:
                    p_papers.add(paper_id)
    finally:
        for handle, _ in writers.values():
            handle.close()

    summaries: dict[str, object] = {}
    for label, authors in pools.items():
        missing = authors - set(history_counts[label])
        if missing:
            raise RuntimeError(f"{label}: {len(missing)} candidates lack history rows")
        summaries[label] = {
            "candidate_authors": len(authors),
            "author_history_edges": sum(history_counts[label].values()),
            "unique_history_papers": len(paper_sets[label]),
            "minimum_history_rows": min(history_counts[label].values()),
            "maximum_history_rows": max(history_counts[label].values()),
        }

    shared_fos = output_root / "coverage_sensitivity/shared_history_inputs/history_paper_fos_weights.tsv"
    fos_report = build_shared_fos_union(
        args.p_fos_weights,
        args.g_fos_weights,
        p_papers,
        shared_fos,
    )
    return {
        "pool_histories": summaries,
        "union_history_papers": len(union_papers),
        "shared_fos_weights": str(shared_fos),
        "shared_fos_report": fos_report,
    }


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    fractions = parse_fractions(args.fractions)
    p_rows = load_candidate_rows(args.p_pool)
    g_rows = load_candidate_rows(args.g_pool)
    p_authors = set(p_rows)
    g_authors = set(g_rows)
    if len(p_authors) != len(g_authors):
        raise ValueError(f"P and G sizes differ: {len(p_authors)} vs {len(g_authors)}")

    teams = load_test_teams(args.test_jsonl)
    gt_authors = {author_id for _, team in teams for author_id in team}
    if not gt_authors <= g_authors:
        raise ValueError(f"G is missing {len(gt_authors - g_authors)} test members")

    pair_map = load_pair_map(args.replacement_log)
    natural_gt = gt_authors & p_authors
    replaceable_gt = gt_authors - p_authors
    if set(pair_map) != replaceable_gt:
        raise ValueError(
            "replacement-log inserted members do not equal G\\P test members: "
            f"missing={len(replaceable_gt - set(pair_map))}, "
            f"extra={len(set(pair_map) - replaceable_gt)}"
        )
    distractors = set(pair_map.values())
    if distractors != p_authors - g_authors:
        raise ValueError("replacement-log distractors do not exactly equal P\\G")
    if distractors & gt_authors:
        raise ValueError("P\\G replacement set unexpectedly contains test members")
    for gt_author, distractor in pair_map.items():
        if g_rows[gt_author]["history_stratum"] != p_rows[distractor]["history_stratum"]:
            raise ValueError(f"history-stratum mismatch for pair {gt_author}/{distractor}")

    ranked_replaceable = sorted(
        replaceable_gt,
        key=lambda author_id: stable_key(args.seed, "coverage_retention", author_id),
    )
    rank_by_author = {
        author_id: rank for rank, author_id in enumerate(ranked_replaceable, start=1)
    }

    pools: dict[str, set[str]] = {}
    summaries: list[dict[str, object]] = []
    member_plan: list[dict[str, object]] = []
    for author_id in sorted(gt_authors, key=author_sort_key):
        member_plan.append(
            {
                "gt_author_id": author_id,
                "shared_by_p_and_g": int(author_id in natural_gt),
                "replaceable_from_p": int(author_id in pair_map),
                "retention_rank_among_replaceable": rank_by_author.get(author_id, ""),
                "paired_p_distractor_id": pair_map.get(author_id, ""),
                "history_stratum": g_rows[author_id]["history_stratum"],
            }
        )

    for fraction in fractions:
        target_count = int(
            (fraction * len(gt_authors)).to_integral_value(rounding=ROUND_HALF_UP)
        )
        retain_replaceable_count = target_count - len(natural_gt)
        if retain_replaceable_count < 0:
            raise ValueError(
                f"target {fraction} retains {target_count} members, below the "
                f"irreducible P/G overlap of {len(natural_gt)}"
            )
        if retain_replaceable_count > len(ranked_replaceable):
            raise ValueError(f"target {fraction} exceeds available G coverage")

        retained_replaceable = set(ranked_replaceable[:retain_replaceable_count])
        retained_gt = natural_gt | retained_replaceable
        removed_gt = replaceable_gt - retained_replaceable
        restored_distractors = {pair_map[author_id] for author_id in removed_gt}
        pool = (g_authors - removed_gt) | restored_distractors
        label = f"gt_coverage_{fraction_label(fraction)}_10k"
        if len(pool) != len(g_authors):
            raise RuntimeError(f"{label}: pool size changed to {len(pool)}")
        if pool & gt_authors != retained_gt:
            raise RuntimeError(f"{label}: unexpected GT membership")
        if not restored_distractors <= p_authors - g_authors:
            raise RuntimeError(f"{label}: distractor outside P\\G")
        pools[label] = pool

        candidate_rows: list[dict[str, object]] = []
        for author_id in sorted(pool, key=author_sort_key):
            base = g_rows.get(author_id) or p_rows[author_id]
            if author_id in restored_distractors:
                sensitivity_source = "restored_p_distractor"
            elif author_id in gt_authors:
                sensitivity_source = "retained_ground_truth"
            else:
                sensitivity_source = "retained_g_distractor"
            candidate_rows.append(
                {
                    "author_id": author_id,
                    "pre2019_history_count": base["pre2019_history_count"],
                    "history_stratum": base["history_stratum"],
                    "source": base.get("source", ""),
                    "sensitivity_source": sensitivity_source,
                }
            )
        pool_dir = output_root / label
        write_tsv(
            pool_dir / "candidate_pool.tsv",
            candidate_rows,
            (
                "author_id",
                "pre2019_history_count",
                "history_stratum",
                "source",
                "sensitivity_source",
            ),
        )
        write_tsv(
            pool_dir / "test_gt_coverage.tsv",
            [
                {
                    "author_id": author_id,
                    "in_candidate_pool": int(author_id in pool),
                    "shared_by_p_and_g": int(author_id in natural_gt),
                    "retention_rank_among_replaceable": rank_by_author.get(author_id, ""),
                }
                for author_id in sorted(gt_authors, key=author_sort_key)
            ],
            (
                "author_id",
                "in_candidate_pool",
                "shared_by_p_and_g",
                "retention_rank_among_replaceable",
            ),
        )
        replacement_rows = [
            {
                "removed_gt_author_id": author_id,
                "restored_p_distractor_id": pair_map[author_id],
                "history_stratum": g_rows[author_id]["history_stratum"],
            }
            for author_id in sorted(removed_gt, key=author_sort_key)
        ]
        write_tsv(
            pool_dir / "replacement_log.tsv",
            replacement_rows,
            ("removed_gt_author_id", "restored_p_distractor_id", "history_stratum"),
        )

        task_rows: list[dict[str, object]] = []
        for paper_id, team in teams:
            covered = sum(author_id in pool for author_id in team)
            task_rows.append(
                {
                    "paper_id": paper_id,
                    "ground_truth_members": len(team),
                    "covered_ground_truth_members": covered,
                    "candidate_recall": covered / len(team),
                    "fully_covered": int(covered == len(team)),
                }
            )
        write_tsv(
            pool_dir / "task_gt_coverage.tsv",
            task_rows,
            (
                "paper_id",
                "ground_truth_members",
                "covered_ground_truth_members",
                "candidate_recall",
                "fully_covered",
            ),
        )
        summaries.append(
            {
                "pool_label": label,
                "target_gt_coverage": float(fraction),
                "target_gt_members_rounded": target_count,
                "actual_gt_members": len(pool & gt_authors),
                "actual_gt_coverage": len(pool & gt_authors) / len(gt_authors),
                "candidate_authors": len(pool),
                "retained_shared_p_g_gt": len(natural_gt),
                "retained_replaceable_gt": len(retained_replaceable),
                "removed_gt": len(removed_gt),
                "restored_p_distractors": len(restored_distractors),
                "macro_task_candidate_recall": sum(
                    float(row["candidate_recall"]) for row in task_rows
                )
                / len(task_rows),
                "fully_covered_tasks": sum(int(row["fully_covered"]) for row in task_rows),
                "fully_covered_task_rate": sum(
                    int(row["fully_covered"]) for row in task_rows
                )
                / len(task_rows),
            }
        )

    # Verify nesting: higher-coverage pools must contain every GT retained by a
    # lower-coverage pool, while lower-coverage pools contain every restored P
    # distractor present at a higher removal level.
    labels_by_fraction = [f"gt_coverage_{fraction_label(value)}_10k" for value in fractions]
    for lower, higher in zip(labels_by_fraction, labels_by_fraction[1:]):
        if not (pools[lower] & gt_authors) <= (pools[higher] & gt_authors):
            raise RuntimeError(f"GT sets are not nested: {lower} vs {higher}")
        if not (pools[higher] - g_authors) <= (pools[lower] - g_authors):
            raise RuntimeError(f"restored distractors are not nested: {lower} vs {higher}")

    sensitivity_root = output_root / "coverage_sensitivity"
    write_tsv(
        sensitivity_root / "member_plan.tsv",
        member_plan,
        (
            "gt_author_id",
            "shared_by_p_and_g",
            "replaceable_from_p",
            "retention_rank_among_replaceable",
            "paired_p_distractor_id",
            "history_stratum",
        ),
    )
    write_tsv(
        sensitivity_root / "construction_summary.tsv",
        summaries,
        tuple(summaries[0]),
    )

    history_report: dict[str, object] | None = None
    if not args.skip_history_inputs:
        history_report = prepare_history_inputs(args, pools, output_root)

    manifest = {
        "schema_version": 1,
        "construction": "G minus removed GT plus each GT's original matched P distractor",
        "seed": args.seed,
        "requested_fractions": [float(value) for value in fractions],
        "pool_size": len(g_authors),
        "test_tasks": len(teams),
        "unique_test_members": len(gt_authors),
        "shared_p_g_test_members_always_retained": len(natural_gt),
        "replaceable_g_minus_p_test_members": len(replaceable_gt),
        "available_p_minus_g_distractors": len(distractors),
        "p_pool": str(args.p_pool.resolve()),
        "g_pool": str(args.g_pool.resolve()),
        "replacement_log": str(args.replacement_log.resolve()),
        "test_jsonl": str(args.test_jsonl.resolve()),
        "pools": summaries,
        "history_inputs": history_report,
    }
    sensitivity_root.mkdir(parents=True, exist_ok=True)
    (sensitivity_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
