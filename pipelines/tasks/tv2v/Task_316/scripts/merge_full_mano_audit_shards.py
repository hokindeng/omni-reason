#!/usr/bin/env python3
"""Verify and merge a complete disjoint set of Task 316 Full MANO audit shards."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.audit_full_mano_alignment import SCHEMA as SOURCE_SCHEMA  # noqa: E402
from scripts.stream_extract_selected import digest, validate_plan  # noqa: E402


SCHEMA = "task316-gigahands-full-mano-alignment-audit-merged/1"
COMMON_FIELDS = (
    "plan_digest",
    "runtime",
    "model_identity",
    "thresholds_frozen",
    "plan_source_unit_count",
)


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    unsigned = {key: value for key, value in report.items() if key != "report_digest"}
    if report.get("report_digest") != digest(unsigned):
        raise ValueError(f"Full MANO shard digest mismatch: {path}")
    return {
        "path": str(Path(path).resolve()),
        "sha256": file_sha256(path),
        "report": report,
    }


def merge_reports(plan, loaded_reports):
    validate_plan(plan)
    if not loaded_reports:
        raise ValueError("at least one Full MANO shard is required")
    reports = [loaded["report"] for loaded in loaded_reports]
    if any(report.get("schema") != SOURCE_SCHEMA for report in reports):
        raise ValueError("Full MANO shard schema mismatch")
    reference = reports[0]
    for report in reports:
        for field in COMMON_FIELDS:
            if report.get(field) != reference.get(field):
                raise ValueError(f"Full MANO shards disagree on {field}")
        if report["plan_digest"] != plan["plan_digest"]:
            raise ValueError("Full MANO shard plan digest mismatch")
        if report["source_unit_count"] != len(report.get("records", [])):
            raise ValueError("Full MANO shard record count mismatch")
    shard_count = reference.get("shard", {}).get("count")
    if not isinstance(shard_count, int) or len(reports) != shard_count:
        raise ValueError("Full MANO shard set is incomplete")
    by_index = {}
    for loaded in loaded_reports:
        report = loaded["report"]
        index = report.get("shard", {}).get("index")
        if report.get("shard", {}).get("count") != shard_count or index in by_index:
            raise ValueError("Full MANO shard coordinates mismatch")
        by_index[index] = loaded
    if set(by_index) != set(range(shard_count)):
        raise ValueError("Full MANO shard indexes are incomplete")

    record_by_unit = {}
    input_shards = []
    for shard_index in range(shard_count):
        loaded = by_index[shard_index]
        report = loaded["report"]
        expected = [
            unit["unit_id"]
            for global_index, unit in enumerate(plan["source_units"])
            if global_index % shard_count == shard_index
        ]
        observed = [record.get("unit_id") for record in report["records"]]
        if observed != expected:
            raise ValueError(f"Full MANO shard {shard_index} unit ordering mismatch")
        for record in report["records"]:
            if record["unit_id"] in record_by_unit:
                raise ValueError("duplicate Full MANO audit unit")
            record_by_unit[record["unit_id"]] = record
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
        raise ValueError("merged Full MANO audit does not exactly cover the plan")
    records = [record_by_unit[unit_id] for unit_id in ordered_ids]
    error_counts = {}
    for record in records:
        if record.get("status") not in {"measured", "excluded"}:
            raise ValueError("invalid Full MANO audit status")
        if record["status"] == "excluded":
            error = record.get("error")
            if not isinstance(error, str) or not error:
                raise ValueError("excluded Full MANO audit record lacks error")
            error_counts[error] = error_counts.get(error, 0) + 1
    merged = {
        "schema": SCHEMA,
        "source_schema": SOURCE_SCHEMA,
        "plan_digest": plan["plan_digest"],
        "materialization_plan": reference["materialization_plan"],
        "hand_root": reference["hand_root"],
        "runtime": reference["runtime"],
        "model_identity": reference["model_identity"],
        "thresholds_frozen": reference["thresholds_frozen"],
        "shard_count": shard_count,
        "input_shards": input_shards,
        "plan_source_unit_count": len(records),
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
    merged = merge_reports(plan, [load_report(path) for path in args.shards])
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite merged Full MANO audit: {output}")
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
