#!/usr/bin/env python3
"""Verify and merge a complete disjoint set of Task 316 visual-audit shards."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import digest, validate_plan  # noqa: E402


SOURCE_SCHEMA = "task316-gigahands-full-visual-alignment-privacy-audit/2"
MERGED_SCHEMA = "task316-gigahands-full-visual-alignment-privacy-audit-merged/1"
COMMON_FIELDS = (
    "plan_digest",
    "runtime",
    "visual_alignment_sampling",
    "face_screening",
    "thresholds_frozen",
    "privacy_human_disposition_complete",
    "text_screening_complete",
    "plan_source_unit_count",
)


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_verified_report(path):
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse visual-audit shard: {path}") from exc
    stored = report.get("report_digest")
    unsigned = {key: value for key, value in report.items() if key != "report_digest"}
    if stored != digest(unsigned):
        raise ValueError(f"visual-audit shard digest mismatch: {path}")
    return {
        "path": str(Path(path).resolve()),
        "sha256": file_sha256(path),
        "report": report,
    }


def merge_reports(plan, loaded_reports):
    validate_plan(plan)
    if not loaded_reports:
        raise ValueError("at least one visual-audit shard is required")
    reports = [loaded["report"] for loaded in loaded_reports]
    if any(report.get("schema") != SOURCE_SCHEMA for report in reports):
        raise ValueError("visual-audit shard schema mismatch")
    reference = reports[0]
    for report in reports:
        for field in COMMON_FIELDS:
            if report.get(field) != reference.get(field):
                raise ValueError(f"visual-audit shards disagree on {field}")
        if report.get("plan_digest") != plan["plan_digest"]:
            raise ValueError("visual-audit shard plan digest mismatch")
        if report.get("plan_source_unit_count") != len(plan["source_units"]):
            raise ValueError("visual-audit shard plan source-unit count mismatch")
        if report.get("source_unit_count") != len(report.get("records", [])):
            raise ValueError("visual-audit shard record count mismatch")

    shard_count = reference.get("shard", {}).get("count")
    if not isinstance(shard_count, int) or shard_count < 1:
        raise ValueError("visual-audit shard count is invalid")
    if len(reports) != shard_count:
        raise ValueError("visual-audit shard set is incomplete")
    by_index = {}
    for loaded in loaded_reports:
        report = loaded["report"]
        shard = report.get("shard", {})
        index = shard.get("index")
        if shard.get("count") != shard_count or not isinstance(index, int):
            raise ValueError("visual-audit shard coordinates mismatch")
        if index in by_index:
            raise ValueError("duplicate visual-audit shard index")
        by_index[index] = loaded
    if set(by_index) != set(range(shard_count)):
        raise ValueError("visual-audit shard indexes are not complete")

    record_by_unit = {}
    input_shards = []
    for shard_index in range(shard_count):
        loaded = by_index[shard_index]
        report = loaded["report"]
        expected_ids = [
            unit["unit_id"]
            for global_index, unit in enumerate(plan["source_units"])
            if global_index % shard_count == shard_index
        ]
        observed_ids = [record.get("unit_id") for record in report["records"]]
        if observed_ids != expected_ids:
            raise ValueError(f"visual-audit shard {shard_index} unit ordering mismatch")
        for record in report["records"]:
            unit_id = record["unit_id"]
            if unit_id in record_by_unit:
                raise ValueError(f"duplicate visual-audit unit: {unit_id}")
            record_by_unit[unit_id] = record
        input_shards.append(
            {
                "index": shard_index,
                "path": loaded["path"],
                "sha256": loaded["sha256"],
                "report_digest": report["report_digest"],
                "source_unit_count": report["source_unit_count"],
                "elapsed_seconds": report["elapsed_seconds"],
            }
        )

    ordered_ids = [unit["unit_id"] for unit in plan["source_units"]]
    if set(record_by_unit) != set(ordered_ids):
        raise ValueError("merged visual-audit units do not exactly cover the plan")
    records = [record_by_unit[unit_id] for unit_id in ordered_ids]
    error_counts = {}
    for record in records:
        if record.get("status") not in {"measured", "excluded"}:
            raise ValueError(f"invalid visual-audit status for {record.get('unit_id')}")
        if record["status"] == "excluded":
            error = record.get("error")
            if not isinstance(error, str) or not error:
                raise ValueError("excluded visual-audit record lacks an error")
            error_counts[error] = error_counts.get(error, 0) + 1

    merged = {
        "schema": MERGED_SCHEMA,
        "source_schema": SOURCE_SCHEMA,
        "plan_digest": plan["plan_digest"],
        "materialization_plan": reference["materialization_plan"],
        "rgb_root": reference["rgb_root"],
        "hand_root": reference["hand_root"],
        "runtime": reference["runtime"],
        "visual_alignment_sampling": reference["visual_alignment_sampling"],
        "face_screening": reference["face_screening"],
        "thresholds_frozen": reference["thresholds_frozen"],
        "privacy_human_disposition_complete": reference[
            "privacy_human_disposition_complete"
        ],
        "text_screening_complete": reference["text_screening_complete"],
        "shard_count": shard_count,
        "input_shards": input_shards,
        "plan_source_unit_count": len(plan["source_units"]),
        "source_unit_count": len(records),
        "measured_unit_count": sum(
            record["status"] == "measured" for record in records
        ),
        "excluded_unit_count": sum(
            record["status"] == "excluded" for record in records
        ),
        "error_counts": dict(sorted(error_counts.items())),
        "records": records,
        "shard_elapsed_seconds_sum": round(
            sum(report["elapsed_seconds"] for report in reports), 3
        ),
        "shard_elapsed_seconds_max": max(
            report["elapsed_seconds"] for report in reports
        ),
    }
    merged["report_digest"] = digest(merged)
    return merged


def run(args):
    plan = json.loads(args.materialization_plan.read_text(encoding="utf-8"))
    loaded = [load_verified_report(path) for path in args.shards]
    merged = merge_reports(plan, loaded)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite merged visual audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps({key: value for key, value in merged.items() if key != "records"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-plan", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
