#!/usr/bin/env python3
"""Build label-independent and GT-covered 10K DBLP candidate-pool histories.

The label-independent pool is selected and written using only pre-cutoff DBLP
records. Test labels are loaded only after that file has been frozen. Both
candidate pools then receive schema-compatible ``expert_history_inputs``
directories in a single second scan of DBLP v12.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Iterable, TextIO


STRATA = (
    ("5-9", 5, 9),
    ("10-19", 10, 19),
    ("20-49", 20, 49),
    ("50+", 50, None),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dblp-json", required=True)
    parser.add_argument("--fos-map", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--cutoff-year", type=int, default=2019)
    parser.add_argument("--minimum-history", type=int, default=5)
    parser.add_argument("--pool-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--progress-every", type=int, default=250_000)
    return parser.parse_args()


def iter_json_objects(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            text = raw.strip()
            if not text or text in {"[", "]"}:
                continue
            if text.startswith(","):
                text = text[1:]
            if text.endswith(","):
                text = text[:-1]
            if not text.startswith("{"):
                continue
            try:
                yield json.loads(text)
            except json.JSONDecodeError:
                continue


def safe_year(row: dict) -> int | None:
    try:
        return int(row.get("year"))
    except (TypeError, ValueError):
        return None


def extract_author_ids(row: dict) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for author in row.get("authors") or []:
        if not isinstance(author, dict) or author.get("id") is None:
            continue
        author_id = str(author["id"]).strip()
        if author_id and author_id not in seen:
            result.append(author_id)
            seen.add(author_id)
    return result


def usable_text_record(row: dict) -> bool:
    if str(row.get("title") or "").strip():
        return True
    indexed = row.get("indexed_abstract")
    return isinstance(indexed, dict) and bool(indexed.get("InvertedIndex"))


def reconstruct_abstract(indexed_abstract: object) -> str:
    if not isinstance(indexed_abstract, dict):
        return ""
    inverted = indexed_abstract.get("InvertedIndex")
    if not isinstance(inverted, dict):
        return ""
    try:
        length = int(indexed_abstract.get("IndexLength") or 0)
    except (TypeError, ValueError):
        length = 0
    positions: dict[int, str] = {}
    for token, indices in inverted.items():
        if not isinstance(indices, list):
            continue
        for raw_index in indices:
            try:
                positions[int(raw_index)] = str(token)
            except (TypeError, ValueError):
                continue
    if length <= 0:
        length = max(positions, default=-1) + 1
    return " ".join(positions.get(index, "") for index in range(length)).strip()


def stable_key(seed: int, namespace: str, author_id: str) -> bytes:
    value = f"{seed}:{namespace}:{author_id}".encode("utf-8")
    return hashlib.sha256(value).digest()


def stratum_for_count(count: int) -> str:
    for label, lower, upper in STRATA:
        if count >= lower and (upper is None or count <= upper):
            return label
    raise ValueError(f"history count {count} is below the eligible range")


def proportional_quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    universe_size = sum(sizes.values())
    if total > universe_size:
        raise ValueError(f"pool size {total} exceeds eligible universe {universe_size}")
    exact = {label: total * size / universe_size for label, size in sizes.items()}
    quotas = {label: math.floor(value) for label, value in exact.items()}
    remainder = total - sum(quotas.values())
    order = sorted(sizes, key=lambda label: (-(exact[label] - quotas[label]), label))
    for label in order[:remainder]:
        quotas[label] += 1
    return quotas


def write_candidate_pool(
    path: Path,
    author_ids: set[str],
    history_counts: dict[str, int],
    sources: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["author_id", "pre2019_history_count", "history_stratum", "source"])
        for author_id in sorted(author_ids, key=lambda value: int(value)):
            count = history_counts[author_id]
            writer.writerow([author_id, count, stratum_for_count(count), sources[author_id]])


def write_gt_coverage(path: Path, gt_authors: set[str], pool: set[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["author_id", "in_candidate_pool"])
        for author_id in sorted(gt_authors, key=lambda value: int(value)):
            writer.writerow([author_id, int(author_id in pool)])


def load_gt_authors(path: Path) -> tuple[set[str], list[set[str]]]:
    authors: set[str] = set()
    teams: list[set[str]] = []
    for row in iter_json_objects(path):
        team = {str(value) for value in row.get("team_author_ids") or [] if str(value).strip()}
        if not team:
            for member in row.get("team_members") or []:
                if isinstance(member, dict) and member.get("author_id") is not None:
                    team.add(str(member["author_id"]))
        if team:
            authors.update(team)
            teams.append(team)
    if not authors:
        raise ValueError(f"no test authors found in {path}")
    return authors, teams


def load_fos_maps(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    name_to_id: dict[str, str] = {}
    id_to_name: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            fos_id, normalized, display = parts[0].strip(), parts[2].strip(), parts[3].strip()
            if not fos_id:
                continue
            id_to_name[fos_id] = display or normalized or fos_id
            if normalized:
                name_to_id[normalized.lower()] = fos_id
            if display:
                name_to_id[display.lower()] = fos_id
    return name_to_id, id_to_name


class PoolWriters:
    def __init__(self, label: str, pool: set[str], directory: Path, stack: ExitStack):
        self.label = label
        self.pool = pool
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.text_handle: TextIO = stack.enter_context(
            (directory / "history_paper_texts.jsonl").open("w", encoding="utf-8")
        )
        author_handle = stack.enter_context(
            (directory / "author_history_papers.tsv").open("w", encoding="utf-8", newline="")
        )
        fos_handle = stack.enter_context(
            (directory / "history_paper_fos_weights.tsv").open("w", encoding="utf-8", newline="")
        )
        self.author_writer = csv.writer(author_handle, delimiter="\t")
        self.author_writer.writerow(["author_id", "author_name", "history_paper_id"])
        self.fos_writer = csv.writer(fos_handle, delimiter="\t")
        self.fos_writer.writerow(["paper_id", "fos_id", "fos_name", "weight"])
        self.history_counts: Counter[str] = Counter()
        self.unique_papers = 0
        self.fos_rows = 0
        self.skipped_no_text = 0

    def write_paper(
        self,
        row: dict,
        paper_id: str,
        year: int,
        all_author_ids: list[str],
        matched: list[str],
        names: dict[str, str],
        title: str,
        abstract: str,
        fos_rows: list[tuple[str, str, str]],
    ) -> None:
        text = "\n".join(part for part in (title, abstract) if part).strip()
        if not text:
            self.skipped_no_text += 1
            return
        payload = {
            "id": paper_id,
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "text": text,
            "year": year,
            "matched_smoke_author_ids": matched,
            "all_author_ids": all_author_ids,
        }
        self.text_handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        self.text_handle.write("\n")
        for author_id in matched:
            self.author_writer.writerow([author_id, names.get(author_id, ""), paper_id])
            self.history_counts[author_id] += 1
        for fos_id, fos_name, weight in fos_rows:
            self.fos_writer.writerow([paper_id, fos_id, fos_name, weight])
            self.fos_rows += 1
        self.unique_papers += 1


def write_summary(
    writer: PoolWriters,
    args: argparse.Namespace,
    scanned: int,
    gt_authors: set[str],
    teams: list[set[str]],
) -> None:
    counts = writer.history_counts
    missing = writer.pool - set(counts)
    below_minimum = {author_id for author_id, count in counts.items() if count < args.minimum_history}
    complete_teams = sum(1 for team in teams if team <= writer.pool)
    rows = [
        ("pool_label", writer.label),
        ("dblp_json", args.dblp_json),
        ("test_jsonl", args.test_jsonl),
        ("cutoff_year", args.cutoff_year),
        ("minimum_history", args.minimum_history),
        ("sampling_seed", args.seed),
        ("scanned_records", scanned),
        ("candidate_authors", len(writer.pool)),
        ("authors_with_text_history", len(counts)),
        ("authors_missing_text_history", len(missing)),
        ("authors_below_minimum_text_history", len(below_minimum)),
        ("unique_history_papers_with_text", writer.unique_papers),
        ("author_history_edges", sum(counts.values())),
        ("min_history_per_author", min(counts.values()) if counts else 0),
        ("max_history_per_author", max(counts.values()) if counts else 0),
        ("mean_history_per_author", sum(counts.values()) / len(counts) if counts else 0),
        ("skipped_history_papers_no_text", writer.skipped_no_text),
        ("fos_weight_rows", writer.fos_rows),
        ("test_gt_authors", len(gt_authors)),
        ("test_gt_authors_in_pool", len(gt_authors & writer.pool)),
        ("test_gt_author_coverage", len(gt_authors & writer.pool) / len(gt_authors)),
        ("test_tasks", len(teams)),
        ("fully_gt_covered_test_tasks", complete_teams),
        ("fully_gt_covered_test_task_rate", complete_teams / len(teams)),
    ]
    with (writer.directory / "summary.tsv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t").writerows([["metric", "value"], *rows])
    if missing or below_minimum:
        raise RuntimeError(
            f"{writer.label}: missing={len(missing)}, below_minimum={len(below_minimum)}"
        )


def main() -> None:
    args = parse_args()
    dblp_path = Path(args.dblp_json)
    fos_map_path = Path(args.fos_map)
    test_path = Path(args.test_jsonl)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)

    history_counts: Counter[str] = Counter()
    scanned_first = 0
    usable_papers_first = 0
    print("phase=1_count_pre2019_histories", file=sys.stderr, flush=True)
    for row in iter_json_objects(dblp_path):
        scanned_first += 1
        if args.progress_every and scanned_first % args.progress_every == 0:
            print(
                f"phase=1 scanned={scanned_first} distinct_authors={len(history_counts)}",
                file=sys.stderr,
                flush=True,
            )
        year = safe_year(row)
        if year is None or year >= args.cutoff_year or row.get("id") is None:
            continue
        if not usable_text_record(row):
            continue
        author_ids = extract_author_ids(row)
        if not author_ids:
            continue
        usable_papers_first += 1
        history_counts.update(author_ids)

    eligible = {
        author_id: count
        for author_id, count in history_counts.items()
        if count >= args.minimum_history
    }
    del history_counts
    strata_members: dict[str, list[str]] = {label: [] for label, _, _ in STRATA}
    for author_id, count in eligible.items():
        strata_members[stratum_for_count(count)].append(author_id)
    strata_sizes = {label: len(values) for label, values in strata_members.items()}
    quotas = proportional_quotas(strata_sizes, args.pool_size)

    sampled: set[str] = set()
    for label, members in strata_members.items():
        members.sort(key=lambda author_id: stable_key(args.seed, "sample", author_id))
        sampled.update(members[: quotas[label]])
    if len(sampled) != args.pool_size:
        raise RuntimeError(f"sampled {len(sampled)} authors instead of {args.pool_size}")

    independent_parent = root / "pre2019_sampled_10k"
    independent_sources = {author_id: "pre2019_stratified_sample" for author_id in sampled}
    # This membership file is intentionally written before test labels are loaded.
    write_candidate_pool(
        independent_parent / "candidate_pool.tsv", sampled, eligible, independent_sources
    )
    with (root / "eligible_pre2019_author_counts.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["author_id", "pre2019_history_count", "history_stratum"])
        for author_id in sorted(eligible, key=lambda value: int(value)):
            writer.writerow([author_id, eligible[author_id], stratum_for_count(eligible[author_id])])

    print(
        f"phase=1_complete scanned={scanned_first} eligible={len(eligible)} sampled={len(sampled)}",
        file=sys.stderr,
        flush=True,
    )
    print("phase=2_load_test_labels_and_build_control", file=sys.stderr, flush=True)
    gt_authors, teams = load_gt_authors(test_path)
    ineligible_gt = gt_authors - set(eligible)
    if ineligible_gt:
        raise RuntimeError(f"{len(ineligible_gt)} GT authors are not in the pre-2019 eligible universe")

    control = set(sampled)
    missing_gt = sorted(
        gt_authors - control,
        key=lambda author_id: stable_key(args.seed, "insert_gt", author_id),
    )
    removable_by_stratum: dict[str, list[str]] = {label: [] for label, _, _ in STRATA}
    for author_id in sampled - gt_authors:
        removable_by_stratum[stratum_for_count(eligible[author_id])].append(author_id)
    for values in removable_by_stratum.values():
        values.sort(key=lambda author_id: stable_key(args.seed, "remove", author_id), reverse=True)
    global_removable = sorted(
        sampled - gt_authors,
        key=lambda author_id: stable_key(args.seed, "remove_fallback", author_id),
        reverse=True,
    )
    still_available = set(sampled - gt_authors)
    replacements: list[tuple[str, str, str, str]] = []
    for gt_author in missing_gt:
        label = stratum_for_count(eligible[gt_author])
        candidates = removable_by_stratum[label]
        while candidates and candidates[-1] not in still_available:
            candidates.pop()
        removed = candidates.pop() if candidates else ""
        if not removed:
            while global_removable and global_removable[-1] not in still_available:
                global_removable.pop()
            if not global_removable:
                raise RuntimeError("ran out of non-GT authors while constructing control pool")
            removed = global_removable.pop()
        still_available.remove(removed)
        control.remove(removed)
        control.add(gt_author)
        replacements.append(
            (removed, gt_author, stratum_for_count(eligible[removed]), label)
        )
    if len(control) != args.pool_size or not gt_authors <= control:
        raise RuntimeError("GT-covered matched-size pool construction failed")

    control_parent = root / "gt_covered_matched_10k"
    control_sources = {
        author_id: ("gt_inserted" if author_id in set(missing_gt) else "retained_pre2019_sample")
        for author_id in control
    }
    write_candidate_pool(control_parent / "candidate_pool.tsv", control, eligible, control_sources)
    control_parent.mkdir(parents=True, exist_ok=True)
    with (control_parent / "replacement_log.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["removed_author_id", "inserted_gt_author_id", "removed_stratum", "inserted_stratum"]
        )
        writer.writerows(replacements)
    write_gt_coverage(independent_parent / "test_gt_coverage.tsv", gt_authors, sampled)
    write_gt_coverage(control_parent / "test_gt_coverage.tsv", gt_authors, control)

    print(
        f"phase=2_complete gt_authors={len(gt_authors)} natural_overlap={len(gt_authors & sampled)} "
        f"inserted={len(missing_gt)}",
        file=sys.stderr,
        flush=True,
    )
    print("phase=3_export_histories", file=sys.stderr, flush=True)
    name_to_id, id_to_name = load_fos_maps(fos_map_path)
    scanned_second = 0
    with ExitStack() as stack:
        outputs = [
            PoolWriters(
                "Pre-2019 Sampled Pool (10K)",
                sampled,
                independent_parent / "expert_history_inputs",
                stack,
            ),
            PoolWriters(
                "GT-Covered Matched-Size Pool (10K)",
                control,
                control_parent / "expert_history_inputs",
                stack,
            ),
        ]
        union = sampled | control
        for row in iter_json_objects(dblp_path):
            scanned_second += 1
            if args.progress_every and scanned_second % args.progress_every == 0:
                status = " ".join(
                    f"{output.label.split()[0]}_papers={output.unique_papers}" for output in outputs
                )
                print(
                    f"phase=3 scanned={scanned_second} {status}",
                    file=sys.stderr,
                    flush=True,
                )
            year = safe_year(row)
            if year is None or year >= args.cutoff_year or row.get("id") is None:
                continue
            all_author_ids = extract_author_ids(row)
            if not set(all_author_ids) & union:
                continue
            title = str(row.get("title") or "").strip()
            abstract = reconstruct_abstract(row.get("indexed_abstract"))
            if not title and not abstract:
                continue
            paper_id = str(row["id"])
            names = {
                str(author["id"]): str(author.get("name") or "")
                for author in row.get("authors") or []
                if isinstance(author, dict) and author.get("id") is not None
            }
            paper_fos: list[tuple[str, str, str]] = []
            for item in row.get("fos") or []:
                if not isinstance(item, dict):
                    continue
                raw_name = str(item.get("name") or "").strip()
                if not raw_name:
                    continue
                try:
                    weight = float(item.get("w", item.get("weight", 0.0)))
                except (TypeError, ValueError):
                    continue
                if weight <= 0:
                    continue
                fos_id = name_to_id.get(raw_name.lower())
                if fos_id:
                    paper_fos.append((fos_id, id_to_name.get(fos_id, raw_name), f"{weight:.8g}"))
            for output in outputs:
                matched = sorted(set(all_author_ids) & output.pool, key=lambda value: int(value))
                if matched:
                    output.write_paper(
                        row,
                        paper_id,
                        year,
                        all_author_ids,
                        matched,
                        names,
                        title,
                        abstract,
                        paper_fos,
                    )

        for output in outputs:
            write_summary(output, args, scanned_second, gt_authors, teams)

    construction_rows = [
        ("dblp_json", dblp_path),
        ("test_jsonl", test_path),
        ("fos_map", fos_map_path),
        ("cutoff_year", args.cutoff_year),
        ("minimum_history", args.minimum_history),
        ("pool_size", args.pool_size),
        ("sampling_seed", args.seed),
        ("first_pass_scanned_records", scanned_first),
        ("first_pass_usable_pre2019_papers", usable_papers_first),
        ("eligible_pre2019_authors", len(eligible)),
        ("test_gt_authors", len(gt_authors)),
        ("independent_pool_gt_overlap", len(gt_authors & sampled)),
        ("independent_pool_gt_coverage", len(gt_authors & sampled) / len(gt_authors)),
        ("gt_authors_inserted_into_control", len(missing_gt)),
        ("second_pass_scanned_records", scanned_second),
    ]
    for label, size in strata_sizes.items():
        construction_rows.append((f"eligible_stratum_{label}", size))
        construction_rows.append((f"sample_quota_{label}", quotas[label]))
    with (root / "pool_construction_summary.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        csv.writer(handle, delimiter="\t").writerows([["metric", "value"], *construction_rows])

    print(f"output_root={root}")
    print(f"eligible_pre2019_authors={len(eligible)}")
    print(f"independent_pool_size={len(sampled)}")
    print(f"independent_pool_gt_overlap={len(gt_authors & sampled)}")
    print(f"gt_covered_pool_size={len(control)}")
    print(f"gt_authors_inserted={len(missing_gt)}")


if __name__ == "__main__":
    main()
