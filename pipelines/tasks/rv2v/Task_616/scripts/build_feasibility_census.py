#!/usr/bin/env python3
"""Seal a complete Task 616 model/QC scan as the accepted Full census."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import SOURCE_EXPECTED_UNITS


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def failure_category(error: str) -> str:
    prefixes = {
        "segmentation confidence too low": "segmentation-confidence-too-low",
        "LV mask area outside safe range": "lv-mask-area-outside-safe-range",
        "LV mask temporal range too small": "lv-mask-temporal-range-too-small",
        "insufficient cardiac extrema": "insufficient-cardiac-extrema",
        "normalized LV volume proxy is degenerate": "normalized-volume-degenerate",
    }
    for prefix, category in prefixes.items():
        if error.startswith(prefix):
            return category
    return "other-frozen-qc-failure"


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected one JSON object: {path}")
    return value


def _write_new_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError(f"short write: {path}")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--audit-s3-uri", required=True)
    parser.add_argument("--audit-version-id", required=True)
    parser.add_argument("--source-census-summary", type=Path, required=True)
    parser.add_argument("--segmentation-model-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_path = args.audit.resolve()
    audit = _load_json(audit_path)
    unsigned_audit = dict(audit)
    claimed_audit = unsigned_audit.pop("audit_sha256", None)
    failures = audit.get("failures")
    if (
        audit.get("schema_version") != "task616-full-feasibility-audit/1"
        or audit.get("status") != "FAIL"
        or audit.get("evaluated_count") != SOURCE_EXPECTED_UNITS
        or not isinstance(failures, list)
        or audit.get("failed_count") != len(failures)
        or audit.get("passed_count") != SOURCE_EXPECTED_UNITS - len(failures)
        or claimed_audit
        != hashlib.sha256(
            json.dumps(
                unsigned_audit, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
    ):
        raise ValueError("full feasibility audit is incomplete or has invalid identity")
    rejected = [
        {**record, "failure_category": failure_category(record["error"])}
        for record in failures
    ]
    ordinals = [record.get("ordinal") for record in rejected]
    if ordinals != sorted(set(ordinals)):
        raise ValueError("full feasibility failures must have unique ascending ordinals")
    if not args.audit_s3_uri.startswith("s3://__OMNI_RV2V_BUCKET__/evidence/"):
        raise ValueError("feasibility audit must use the authorized Evidence namespace")
    if not args.audit_version_id:
        raise ValueError("feasibility audit VersionId is required")
    source_summary = _load_json(args.source_census_summary.resolve())
    if (
        source_summary.get("source_census_sha256")
        != audit["source_census_sha256"]
        or source_summary.get("source_row_count") != SOURCE_EXPECTED_UNITS
        or sum(source_summary.get("split_counts", {}).values())
        != SOURCE_EXPECTED_UNITS
        or source_summary.get("segmentation_model_sha256")
        != args.segmentation_model_sha256
    ):
        raise ValueError("source census summary differs from feasibility audit")
    rejected_split_counts = dict(
        sorted(Counter(record["split"] for record in rejected).items())
    )
    source_split_counts = dict(sorted(source_summary["split_counts"].items()))
    accepted_split_counts = {
        split: count - rejected_split_counts.get(split, 0)
        for split, count in source_split_counts.items()
    }
    failure_category_counts = dict(
        sorted(Counter(record["failure_category"] for record in rejected).items())
    )
    value = {
        "schema_version": "task616-generation-feasibility-census/1",
        "status": "PASS",
        "resolution": "exclude-all-failed-from-accepted-full",
        "source_census_sha256": audit["source_census_sha256"],
        "segmentation_model_sha256": args.segmentation_model_sha256,
        "scanned_source_units": SOURCE_EXPECTED_UNITS,
        "accepted_full_units": audit["passed_count"],
        "rejected_units": audit["failed_count"],
        "source_split_counts": source_split_counts,
        "accepted_split_counts": accepted_split_counts,
        "rejected_split_counts": rejected_split_counts,
        "failure_category_counts": failure_category_counts,
        "ordinal_policy": (
            "preserve original filename-ascending source ordinals and canonical "
            "sample IDs; never renumber accepted units"
        ),
        "qc_policy": (
            "exclude every unit rejected by the unchanged official model and "
            "frozen cycle QC; do not relax thresholds or rescue failures"
        ),
        "audit": {
            "s3_uri": args.audit_s3_uri,
            "version_id": args.audit_version_id,
            "bytes": audit_path.stat().st_size,
            "file_sha256": sha256_file(audit_path),
            "audit_sha256": audit["audit_sha256"],
            "generation_run_id": audit["generation_run_id"],
            "producing_commit": audit["producing_commit"],
            "evaluated_count": audit["evaluated_count"],
            "passed_count": audit["passed_count"],
            "failed_count": audit["failed_count"],
            "readback": "PASS",
        },
        "rejected": rejected,
    }
    value["feasibility_census_sha256"] = canonical_json_sha256(value)
    _write_new_json(args.output.resolve(), value)
    print(
        json.dumps(
            {
                "status": "PASS",
                "accepted_full_units": value["accepted_full_units"],
                "rejected_units": value["rejected_units"],
                "feasibility_census_sha256": value[
                    "feasibility_census_sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
