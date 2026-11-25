#!/usr/bin/env python3
"""Build the complete deterministic Task 241 Full selection from frozen census."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    CLRS_30_ALGORITHMS,
    EXPECTED_FULL_UNITS,
    FULL_SELECTION_SCHEMA,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    sample_id_for,
)
from src.pipeline.full import sha256_file, validate_full_manifest  # noqa: E402
from src.pipeline.pairing import choose_anchor, reserve_anchors, target_is_eligible  # noqa: E402
from src.pipeline.source import iter_algorithm_records, validate_raw_manifest  # noqa: E402
from src.pipeline.timeline import ratio_for_candidate  # noqa: E402


def build_manifest(raw_root: Path, census: dict) -> dict:
    rows = census.get("algorithms")
    if not isinstance(rows, list) or [row.get("algorithm") for row in rows] != list(CLRS_30_ALGORITHMS):
        raise ValueError("admission census algorithm order differs")
    samples = []
    for row in rows:
        algorithm = row["algorithm"]
        anchors = reserve_anchors(iter_algorithm_records(raw_root, algorithm, "train"))
        if len(anchors) != 8:
            raise ValueError(f"frozen anchor count differs: {algorithm}")
        frozen_anchors = row.get("anchors", [])
        if [anchor.record.index for anchor in anchors] != [item["record_index"] for item in frozen_anchors]:
            raise ValueError(f"frozen anchor identities differ: {algorithm}")
        total = admitted_count = 0
        for record in iter_algorithm_records(raw_root, algorithm, "train"):
            total += 1
            if not target_is_eligible(record, anchors):
                continue
            admitted_count += 1
            source_id = f"{algorithm}/train/{record.index}"
            anchor = choose_anchor(record, anchors)
            samples.append({
                "selection_index": len(samples),
                "sample_id": sample_id_for(algorithm, record.index),
                "algorithm": algorithm,
                "record_index": record.index,
                "source_sample_id": source_id,
                "trajectory_length": record.length,
                "ratio_percent": ratio_for_candidate(source_id),
                "reference_source_sample_id": anchor.source_id,
            })
        if admitted_count != row.get("admitted_targets"):
            raise ValueError(f"frozen admitted target count differs: {algorithm}")
        if total != row.get("total"):
            raise ValueError(f"publisher record count differs: {algorithm}")
    manifest = {
        "schema_version": FULL_SELECTION_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "revision": SOURCE_REVISION,
            "split": "train",
            "archive_sha256": SOURCE_ARCHIVE_SHA256,
        },
        "full_sample_count": len(samples),
        "selection_policy": (
            "complete frozen algorithm-major admitted target census after eight isolated "
            "training anchors per algorithm"
        ),
        "samples": samples,
    }
    return validate_full_manifest(manifest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--admission-census",
        type=Path,
        default=TASK_ROOT / "design/2026-08-11-gate-b-admission-census.json",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.summary_output and args.summary_output.exists()):
        raise FileExistsError("Full selection outputs are create-only")
    validate_raw_manifest(args.raw_root, args.raw_manifest)
    manifest = build_manifest(
        args.raw_root,
        json.loads(args.admission_census.read_text(encoding="utf-8")),
    )
    if len(manifest["samples"]) != EXPECTED_FULL_UNITS:
        raise ValueError("Full selection count differs from frozen 29,582-unit contract")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "rv2v-task241-full-selection-summary/1",
        "manifest_sha256": sha256_file(args.output),
        "sample_count": len(manifest["samples"]),
        "first_sample_id": manifest["samples"][0]["sample_id"],
        "last_sample_id": manifest["samples"][-1]["sample_id"],
        "algorithm_count": len({row["algorithm"] for row in manifest["samples"]}),
    }
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
