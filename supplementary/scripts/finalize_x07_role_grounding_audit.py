#!/usr/bin/env python3
"""Apply manual X07 labels and calculate dataset-level audit proportions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_DIR = REPO / "outputs/x07_role_grounding_audit"
SUPPORT_LABELS = ("fully_grounded", "partially_grounded", "unsupported")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [100.0 * (center - half_width), 100.0 * (center + half_width)]


def main() -> None:
    args = parse_args()
    items_path = args.audit_dir / "audit_items.jsonl"
    labels_path = args.audit_dir / "annotation_labels.json"
    items = read_jsonl(items_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    item_ids = {str(row["audit_id"]) for row in items}
    if item_ids != set(labels):
        missing = sorted(item_ids - set(labels))
        extra = sorted(set(labels) - item_ids)
        raise ValueError(f"Annotation ID mismatch; missing={missing}, extra={extra}")

    annotated: list[dict[str, Any]] = []
    for item in items:
        audit_id = str(item["audit_id"])
        support_label, node_relevant, identity_leakage, rationale = labels[audit_id]
        if support_label not in SUPPORT_LABELS:
            raise ValueError(f"Invalid support label for {audit_id}: {support_label}")
        row = dict(item)
        row.update(
            {
                "support_label": support_label,
                "node_relevant": bool(node_relevant),
                "identity_leakage": bool(identity_leakage),
                "rationale": str(rationale),
            }
        )
        annotated.append(row)

    annotated_path = args.audit_dir / "annotated_roles.jsonl"
    with annotated_path.open("w", encoding="utf-8") as handle:
        for row in annotated:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    tsv_fields = [
        "audit_id",
        "dataset",
        "source_row_index_0based",
        "task_id",
        "title",
        "node_id",
        "node_name",
        "node_type",
        "role_description",
        "evidence_from_abstract",
        "all_evidence_exact_substrings",
        "support_label",
        "node_relevant",
        "identity_leakage",
        "rationale",
    ]
    annotations_path = args.audit_dir / "audit_annotations.tsv"
    with annotations_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tsv_fields, delimiter="\t")
        writer.writeheader()
        for row in annotated:
            output = {field: row.get(field, "") for field in tsv_fields}
            output["evidence_from_abstract"] = json.dumps(
                row["evidence_from_abstract"], ensure_ascii=False
            )
            writer.writerow(output)

    summary_rows: list[dict[str, Any]] = []
    summary_json: dict[str, Any] = {
        "rubric": {
            "fully_grounded": "Every substantive paper/patent-specific claim is entailed by the supplied title/abstract; taxonomy labels may set scope but do not establish document facts.",
            "partially_grounded": "The central responsibility is supported, but at least one material modifier, mechanism, condition, or inference is not established by the supplied input.",
            "unsupported": "The central responsibility or its decisive technical details are absent from, or conflict with, the supplied title/abstract.",
            "node_relevant": "The main described responsibility stays within the audited node or its explicitly covered direct descendants, regardless of whether that taxonomy assignment is itself noisy.",
            "identity_leakage": "The role exposes author/inventor identity, affiliation, citation/bibliographic identity, or a record identifier; technical method/product names already in the supplied input do not count.",
        },
        "annotation": "single-pass manual semantic audit by one model annotator",
        "datasets": {},
    }
    for dataset in ("DBLP", "USPTO"):
        rows = [row for row in annotated if row["dataset"] == dataset]
        total = len(rows)
        support_counts = Counter(str(row["support_label"]) for row in rows)
        node_relevant_count = sum(bool(row["node_relevant"]) for row in rows)
        leakage_count = sum(bool(row["identity_leakage"]) for row in rows)
        evidence_exact_count = sum(
            bool(row["all_evidence_exact_substrings"]) for row in rows
        )
        counts = {
            "fully_grounded": support_counts["fully_grounded"],
            "partially_grounded": support_counts["partially_grounded"],
            "unsupported": support_counts["unsupported"],
            "node_relevant": node_relevant_count,
            "identity_leakage": leakage_count,
            "all_evidence_exact_substrings": evidence_exact_count,
        }
        percentages = {
            key: 100.0 * value / total for key, value in counts.items()
        }
        intervals = {
            key: wilson_interval(value, total) for key, value in counts.items()
        }
        summary_json["datasets"][dataset] = {
            "roles": total,
            "counts": counts,
            "percentages": percentages,
            "wilson_95_percent_intervals": intervals,
        }
        summary_rows.append(
            {
                "dataset": dataset,
                "roles": total,
                "fully_grounded_pct": percentages["fully_grounded"],
                "partially_grounded_pct": percentages["partially_grounded"],
                "unsupported_pct": percentages["unsupported"],
                "node_relevant_pct": percentages["node_relevant"],
                "identity_leakage_pct": percentages["identity_leakage"],
                "fully_grounded_count": counts["fully_grounded"],
                "partially_grounded_count": counts["partially_grounded"],
                "unsupported_count": counts["unsupported"],
                "node_relevant_count": counts["node_relevant"],
                "identity_leakage_count": counts["identity_leakage"],
            }
        )

    (args.audit_dir / "audit_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_fields = list(summary_rows[0])
    with (args.audit_dir / "audit_summary.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    rubric = """# X07 role-grounding audit rubric

The unit is one generated task-node role. The three support labels are mutually
exclusive; node relevance and identity leakage are separate binary judgments.

- **Fully grounded:** every substantive paper/patent-specific claim is entailed
  by the supplied title/abstract. A taxonomy label may define scope, but it does
  not by itself establish a fact about the document.
- **Partially grounded:** the central responsibility is supported, but at least
  one material modifier, mechanism, condition, or inference is not established.
- **Unsupported:** the central responsibility or its decisive technical details
  are absent from, or conflict with, the supplied title/abstract.
- **Node-relevant:** the main described responsibility stays within the audited
  node or its explicitly covered direct descendants. This does not judge whether
  the upstream taxonomy assignment itself is correct.
- **Identity leakage:** the role exposes an author/inventor, affiliation,
  citation/bibliographic identity, or record identifier. Technical method or
  product names already present in the supplied input are not treated as leaks.

Sampling is uniform without replacement over all roles in each formal 2019 test
split. The fixed seed is recorded in `sampling_manifest.json`. Percentages are
descriptive estimates from 50 roles per dataset and are not model-wide exact
rates. The annotations are a single-pass manual semantic audit by one model
annotator; independent double annotation is recommended for a paper-ready claim.
"""
    (args.audit_dir / "rubric.md").write_text(rubric, encoding="utf-8")
    print(json.dumps(summary_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
