#!/usr/bin/env python3
"""Compute exact target admission and frozen anchor identities without generating media."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import CLRS_30_ALGORITHMS, SOURCE_ARCHIVE_SHA256, SOURCE_REVISION
from src.pipeline.pairing import reserve_anchors, target_is_eligible
from src.pipeline.source import iter_algorithm_records
from src.pipeline.timeline import ratio_for_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    rows = []
    for algorithm in CLRS_30_ALGORITHMS:
        anchors = reserve_anchors(iter_algorithm_records(args.raw_root, algorithm, args.split))
        total = eligible_length = admitted = 0
        length_histogram: Counter[int] = Counter()
        ratio_histogram: Counter[int] = Counter()
        rejected_anchor_or_duplicate = 0
        for record in iter_algorithm_records(args.raw_root, algorithm, args.split):
            total += 1
            length_histogram[record.length] += 1
            if record.length >= 4:
                eligible_length += 1
            if target_is_eligible(record, anchors):
                admitted += 1
                identity = f"{algorithm}/{args.split}/{record.index}"
                ratio_histogram[ratio_for_candidate(identity)] += 1
            elif record.length >= 4:
                rejected_anchor_or_duplicate += 1
        rows.append({
            "algorithm": algorithm,
            "total": total,
            "length_lt_4": total - eligible_length,
            "eligible_length_ge_4": eligible_length,
            "anchor_or_duplicate_exclusions": rejected_anchor_or_duplicate,
            "admitted_targets": admitted,
            "anchors": [
                {
                    "source_sample_id": anchor.source_id,
                    "record_index": anchor.record.index,
                    "trajectory_length": anchor.record.length,
                    "input_tensor_sha256": anchor.input_sha256,
                    "near_input_tensor_sha256": anchor.near_input_sha256,
                }
                for anchor in anchors
            ],
            "cut_ratio_counts": {str(key): ratio_histogram[key] for key in (35, 50, 65)},
            "min_length": min(length_histogram),
            "max_length": max(length_histogram),
        })
    report = {
        "schema": "task241-rv2v-gate-b-census/1",
        "source_revision": SOURCE_REVISION,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "split": args.split,
        "algorithm_count": len(rows),
        "source_records": sum(row["total"] for row in rows),
        "length_lt_4": sum(row["length_lt_4"] for row in rows),
        "eligible_length_ge_4": sum(row["eligible_length_ge_4"] for row in rows),
        "anchor_count": sum(len(row["anchors"]) for row in rows),
        "anchor_or_duplicate_exclusions": sum(row["anchor_or_duplicate_exclusions"] for row in rows),
        "admitted_targets": sum(row["admitted_targets"] for row in rows),
        "algorithms": rows,
        "writes_external_state": False,
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        if args.report.exists():
            raise SystemExit("refusing to overwrite an existing census report")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
