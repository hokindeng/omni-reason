#!/usr/bin/env python3
"""Build the exact Reference-complete Task320 v3.2 Raw population."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


PLAN_SCHEMA = "task320-v32-reference-complete-reselection-plan/1"
JOURNAL_SCHEMA = "task320-v32-incremental-materialization-journal-row-1.0"
OUTPUT_SCHEMA = "task320-v32-reference-complete-final-raw-population/1"
SOURCE_REVISION = "7371e5fbaff39a78f74df253af790f737657fedd"
QUALITY_CONTRACT = "strict-local-quality-segmentation-v3.1"
V31_PREFIX = (
    "raw/taxonomy/Task_320_urdf_conditioned_egocentric_"
    "human_to_robot_video_editing_data-pipeline/accepted/v3.1/core/"
)
V32_PREFIX = (
    "raw/taxonomy/Task_320_urdf_conditioned_egocentric_"
    "human_to_robot_video_editing_data-pipeline/accepted/v3.2/core/"
)
EXPECTED_NAMES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
VERIFIED_STATUSES = {"uploaded-verified", "already-present-verified"}
SAFE_ID = re.compile(r"^[a-z0-9_]+$")
TIMELINE_FIELDS = (
    "first_position",
    "last_position",
    "first_source_tick",
    "last_source_tick",
    "frame_count",
    "fps",
    "duration_seconds",
    "shorter_than_one_second",
)
CANDIDATE_FIELDS = (
    "sample_id",
    "sequence_index",
    "source_dataset",
    "source_path",
    "replacement_scope",
    "target_name",
    *TIMELINE_FIELDS,
)


class PopulationError(RuntimeError):
    """The planned and materialized v3.2 populations do not agree exactly."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def require_equal(observed: Any, expected: Any, message: str) -> None:
    if observed != expected:
        raise PopulationError(message)


def normalize_uploads(sample: dict[str, Any]) -> list[dict[str, Any]]:
    sample_id = str(sample.get("sample_id") or "")
    uploads = sample.get("uploads")
    if not isinstance(uploads, list) or len(uploads) != 4:
        raise PopulationError(f"sample must declare four uploads: {sample_id}")
    by_name: dict[str, dict[str, Any]] = {}
    for upload in uploads:
        if not isinstance(upload, dict):
            raise PopulationError(f"upload record is not an object: {sample_id}")
        key = str(upload.get("key") or "")
        name = key.rsplit("/", 1)[-1]
        if name in by_name:
            raise PopulationError(f"duplicate upload name: {sample_id}/{name}")
        if upload.get("status") not in VERIFIED_STATUSES:
            raise PopulationError(f"upload is not terminal verified: {key}")
        if not isinstance(upload.get("version_id"), str) or not upload["version_id"]:
            raise PopulationError(f"upload VersionId is missing: {key}")
        if isinstance(upload.get("bytes"), bool) or int(upload.get("bytes", 0)) < 1:
            raise PopulationError(f"upload bytes are invalid: {key}")
        digest = str(upload.get("sha256") or "")
        if len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest):
            raise PopulationError(f"upload SHA-256 is invalid: {key}")
        by_name[name] = dict(upload)
    if set(by_name) != set(EXPECTED_NAMES):
        raise PopulationError(f"upload names differ: {sample_id}")
    return [by_name[name] for name in EXPECTED_NAMES]


def normalize_extra(record: dict[str, Any]) -> dict[str, Any]:
    timeline = record.get("timeline")
    if not isinstance(timeline, dict):
        raise PopulationError("materialized extra lacks timeline")
    sample: dict[str, Any] = {
        field: record.get(field)
        for field in (
            "sample_id",
            "source_dataset",
            "source_path",
            "replacement_scope",
            "target_name",
            "pool_prefix",
            "embodiment_id",
        )
    }
    for field in TIMELINE_FIELDS:
        sample[field] = timeline.get(field)
    sample["uploads"] = normalize_uploads(record)
    return sample


def validate_sample(sample: dict[str, Any], reference_ids: set[str]) -> dict[str, Any]:
    sample_id = str(sample.get("sample_id") or "")
    scope = str(sample.get("replacement_scope") or "")
    embodiment_id = str(sample.get("embodiment_id") or "")
    if not SAFE_ID.fullmatch(sample_id) or scope not in {"hand-only", "hand-arm"}:
        raise PopulationError(f"sample identity is unsafe: {sample_id}")
    if embodiment_id not in reference_ids or "rh5dg2" in embodiment_id.lower():
        raise PopulationError(f"sample is not Reference-complete: {sample_id}")
    if not embodiment_id.startswith(scope + "/"):
        raise PopulationError(f"sample scope/embodiment differs: {sample_id}")
    pool_prefix = str(sample.get("pool_prefix") or "")
    expected_roots = (f"{V31_PREFIX}{scope}/{sample_id}", f"{V32_PREFIX}{scope}/{sample_id}")
    if pool_prefix not in expected_roots:
        raise PopulationError(f"sample pool prefix differs: {sample_id}")
    uploads = normalize_uploads(sample)
    if any(str(upload["key"]).rsplit("/", 1)[0] != pool_prefix for upload in uploads):
        raise PopulationError(f"sample upload escaped its pool prefix: {sample_id}")
    frame_count = int(sample.get("frame_count", 0))
    fps = float(sample.get("fps", 0))
    duration = float(sample.get("duration_seconds", 0))
    shorter = sample.get("shorter_than_one_second")
    if frame_count < 1 or fps < 15 or not 0 < duration <= 10:
        raise PopulationError(f"sample timeline bounds differ: {sample_id}")
    if abs(frame_count / fps - duration) > 1e-6:
        raise PopulationError(f"sample duration differs from frame count/FPS: {sample_id}")
    if not isinstance(shorter, bool) or shorter != (duration < 1.0):
        raise PopulationError(f"sample short label differs: {sample_id}")
    result = dict(sample)
    result["uploads"] = uploads
    return result


def materialized_pending(
    journal_path: Path,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected = {str(item["sample_id"]): item for item in candidates}
    if len(expected) != len(candidates):
        raise PopulationError("planned pending sample IDs are duplicated")
    terminal_sources: set[int] = set()
    observed: dict[str, dict[str, Any]] = {}
    statuses: dict[str, int] = {}
    with journal_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise PopulationError(f"invalid journal JSON at line {line_number}") from error
            require_equal(row.get("schema_version"), JOURNAL_SCHEMA, "journal schema differs")
            status = str(row.get("status") or "")
            statuses[status] = statuses.get(status, 0) + 1
            if status != "complete":
                raise PopulationError(f"v3.2 journal has a non-complete row: {status}")
            sequence_index = int(row["sequence_index"])
            if sequence_index in terminal_sources:
                raise PopulationError(f"duplicate terminal source: {sequence_index}")
            terminal_sources.add(sequence_index)
            for sample in row.get("selected_short_segments", []):
                sample_id = str(sample.get("sample_id") or "")
                if sample_id in observed:
                    raise PopulationError(f"duplicate materialized pending sample: {sample_id}")
                candidate = expected.get(sample_id)
                if candidate is None:
                    raise PopulationError(f"unplanned materialized sample: {sample_id}")
                for field in CANDIDATE_FIELDS:
                    observed_value = sample.get(field)
                    expected_value = candidate.get(field)
                    if field == "duration_seconds":
                        if abs(float(observed_value) - float(expected_value)) > 1e-8:
                            raise PopulationError(f"materialized {field} differs: {sample_id}")
                    elif observed_value != expected_value:
                        raise PopulationError(f"materialized {field} differs: {sample_id}")
                observed[sample_id] = {
                    **sample,
                    "embodiment_id": candidate["embodiment_id"],
                }
    if set(observed) != set(expected):
        raise PopulationError(
            "materialized pending coverage differs: "
            f"missing={sorted(set(expected) - set(observed))[:5]} "
            f"extra={sorted(set(observed) - set(expected))[:5]}"
        )
    if len(terminal_sources) != 452:
        raise PopulationError(f"materialization source count differs: {len(terminal_sources)}")
    return list(observed.values()), {
        "row_count": sum(statuses.values()),
        "terminal_source_count": len(terminal_sources),
        "status_counts": statuses,
    }


def build(plan_path: Path, journal_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require_equal(plan.get("schema_version"), PLAN_SCHEMA, "v3.2 plan schema differs")
    require_equal(plan.get("task"), "Task_320", "v3.2 plan task differs")
    require_equal(plan.get("source_revision"), SOURCE_REVISION, "source revision differs")
    require_equal(plan.get("quality_contract"), QUALITY_CONTRACT, "quality contract differs")
    require_equal(plan.get("planned_sample_count"), 10000, "planned sample count differs")
    require_equal(plan.get("removed_sample_count"), 710, "removed sample count differs")
    require_equal(plan.get("retained_sample_count"), 9290, "retained sample count differs")
    require_equal(
        plan.get("replacement_materialized_count"), 173, "materialized replacement count differs"
    )
    require_equal(
        plan.get("replacement_pending_short_count"), 537, "pending replacement count differs"
    )
    require_equal(plan.get("expected_final_short_count"), 2426, "final short count differs")
    require_equal(
        plan.get("removed_by_embodiment"),
        {"hand-arm/ur5-rh5dg2": 9, "hand-only/rh5dg2": 701},
        "removed embodiment counts differ",
    )
    reference_ids = set(plan.get("reference_complete_embodiment_ids") or [])
    if len(reference_ids) != 19:
        raise PopulationError("Reference-complete embodiment set differs")
    retained = [dict(item) for item in plan.get("retained_samples", [])]
    extras = [normalize_extra(item) for item in plan.get("replacement_materialized_samples", [])]
    pending, journal_summary = materialized_pending(
        journal_path, list(plan.get("selected_short_candidates", []))
    )
    if (len(retained), len(extras), len(pending)) != (9290, 173, 537):
        raise PopulationError("final component counts differ")
    samples = [validate_sample(item, reference_ids) for item in retained + extras + pending]
    samples.sort(key=lambda item: str(item["sample_id"]))
    sample_ids = [str(item["sample_id"]) for item in samples]
    if len(samples) != 10000 or len(set(sample_ids)) != 10000:
        raise PopulationError("final sample identities differ")
    removed_ids = {str(item["sample_id"]) for item in plan.get("removed_samples", [])}
    if removed_ids & set(sample_ids) or len(removed_ids) != 710:
        raise PopulationError("removed RH5DG2 sample identities remain in v3.2")
    uploads = [upload for sample in samples for upload in sample["uploads"]]
    keys = [str(upload["key"]) for upload in uploads]
    if len(keys) != 40000 or len(set(keys)) != 40000:
        raise PopulationError("final object-key identities differ")
    short_count = sum(bool(item["shorter_than_one_second"]) for item in samples)
    if short_count != 2426:
        raise PopulationError(f"final short count differs: {short_count}")
    v31_count = sum(str(item["pool_prefix"]).startswith(V31_PREFIX) for item in samples)
    v32_count = sum(str(item["pool_prefix"]).startswith(V32_PREFIX) for item in samples)
    if (v31_count, v32_count) != (9463, 537):
        raise PopulationError(f"final prefix counts differ: {(v31_count, v32_count)}")
    return {
        "schema_version": OUTPUT_SCHEMA,
        "task": "Task_320",
        "status": "REFERENCE_COMPLETE",
        "source_revision": SOURCE_REVISION,
        "quality_contract": QUALITY_CONTRACT,
        "selection_policy": plan["selection_policy"],
        "selection_salt": plan["selection_salt"],
        "reference_complete_embodiment_ids": sorted(reference_ids),
        "removed_sample_count": 710,
        "removed_by_embodiment": plan["removed_by_embodiment"],
        "retained_v31_selected_count": 9290,
        "replacement_materialized_v31_extra_count": 173,
        "replacement_materialized_v32_count": 537,
        "selected_long_count": 10000 - short_count,
        "selected_short_count": short_count,
        "selected_sample_count": 10000,
        "selected_short_fraction": round(short_count / 10000, 12),
        "selected_by_pool_version": {"v3.1": v31_count, "v3.2": v32_count},
        "payload_object_count": 40000,
        "inputs": {
            "reselection_plan": file_identity(plan_path),
            "materialization_journal": file_identity(journal_path),
            "v31_final_population": plan["v31_final_population"],
            "materialized_extra_inventory": plan["materialized_extra_inventory"],
            "owner_authorization": plan["owner_authorization"],
            "reference_build_summary": plan["reference_build_summary"],
        },
        "materialization": journal_summary,
        "video_payload_downloaded_to_controller": False,
        "video_payload_downloaded_to_local_mac": False,
        "samples": samples,
    }


def write_create_only(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical_json(value) + b"\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = build(args.plan.resolve(), args.journal.resolve())
    write_create_only(args.output.resolve(), value)
    print(
        json.dumps(
            {key: value[key] for key in (
                "schema_version",
                "status",
                "selected_sample_count",
                "selected_long_count",
                "selected_short_count",
                "payload_object_count",
                "selected_by_pool_version",
            )},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
