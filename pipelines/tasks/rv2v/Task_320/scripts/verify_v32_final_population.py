#!/usr/bin/env python3
"""Independently read back every exact object in Task320 Raw v3.2."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from build_v32_final_population import (
    OUTPUT_SCHEMA,
    QUALITY_CONTRACT,
    SOURCE_REVISION,
    V31_PREFIX,
    V32_PREFIX,
    canonical_json,
    sha256_path,
)


EXPECTED_NAMES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}
V31_AUTHORIZATION = "AUTH-20260821-229"
V32_AUTHORIZATION = "owner-task-owner-task320-v32-71183108"
STRICT_THRESHOLDS = {
    "qpos_velocity_rms_max": 0.04,
    "qpos_acceleration_rms_max": 0.05,
    "qpos_jerk_rms_max": 0.075,
    "robot_center_step_max": 0.04,
    "center_tracking_step_max": 0.035,
    "robot_center_acceleration_max": 0.045,
    "center_tracking_acceleration_max": 0.05,
    "robot_area_step_max": 0.015,
    "robot_contour_fscore_min": 0.65,
}


class VerificationError(RuntimeError):
    """An exact VersionId, content, tag, or semantic contract differs."""


def checksum_b64(digest: str) -> str:
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != OUTPUT_SCHEMA or value.get("task") != "Task_320":
        raise VerificationError("final population identity differs")
    expected = {
        "status": "REFERENCE_COMPLETE",
        "source_revision": SOURCE_REVISION,
        "quality_contract": QUALITY_CONTRACT,
        "removed_sample_count": 710,
        "retained_v31_selected_count": 9290,
        "replacement_materialized_v31_extra_count": 173,
        "replacement_materialized_v32_count": 537,
        "selected_long_count": 7574,
        "selected_short_count": 2426,
        "selected_sample_count": 10000,
        "selected_by_pool_version": {"v3.1": 9463, "v3.2": 537},
        "payload_object_count": 40000,
    }
    for field, wanted in expected.items():
        if value.get(field) != wanted:
            raise VerificationError(f"final population {field} differs")
    if float(value.get("selected_short_fraction", -1)) != 0.2426:
        raise VerificationError("final short fraction differs")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != 10000:
        raise VerificationError("final population sample rows differ")
    refs = value.get("reference_complete_embodiment_ids")
    if not isinstance(refs, list) or len(set(refs)) != 19:
        raise VerificationError("final Reference inventory differs")
    if any("rh5dg2" in str(item).lower() for item in refs):
        raise VerificationError("RH5DG2 remains in the Reference inventory")
    return value


def validate_manifest_sample(sample: dict[str, Any], refs: set[str]) -> list[dict[str, Any]]:
    sample_id = str(sample.get("sample_id") or "")
    scope = str(sample.get("replacement_scope") or "")
    embodiment_id = str(sample.get("embodiment_id") or "")
    if not sample_id or scope not in {"hand-only", "hand-arm"}:
        raise VerificationError(f"sample identity differs: {sample_id}")
    if embodiment_id not in refs or "rh5dg2" in embodiment_id.lower():
        raise VerificationError(f"sample Reference differs: {sample_id}")
    pool_prefix = str(sample.get("pool_prefix") or "")
    expected_pool = {
        f"{V31_PREFIX}{scope}/{sample_id}",
        f"{V32_PREFIX}{scope}/{sample_id}",
    }
    if pool_prefix not in expected_pool:
        raise VerificationError(f"sample pool prefix differs: {sample_id}")
    uploads = sample.get("uploads")
    if not isinstance(uploads, list) or len(uploads) != 4:
        raise VerificationError(f"sample upload count differs: {sample_id}")
    by_name: dict[str, dict[str, Any]] = {}
    for upload in uploads:
        key = str(upload.get("key") or "")
        name = key.rsplit("/", 1)[-1]
        if key.rsplit("/", 1)[0] != pool_prefix or name in by_name:
            raise VerificationError(f"sample upload path differs: {key}")
        if not isinstance(upload.get("version_id"), str) or not upload["version_id"]:
            raise VerificationError(f"sample upload VersionId differs: {key}")
        if int(upload.get("bytes", 0)) < 1 or len(str(upload.get("sha256") or "")) != 64:
            raise VerificationError(f"sample upload byte identity differs: {key}")
        by_name[name] = upload
    if set(by_name) != set(EXPECTED_NAMES):
        raise VerificationError(f"sample upload names differ: {sample_id}")
    return [by_name[name] for name in EXPECTED_NAMES]


def verify_version_history(client: Any, expected: dict[str, dict[str, Any]]) -> None:
    observed: dict[str, list[str]] = {key: [] for key in expected}
    delete_markers: set[str] = set()
    paginator = client.get_paginator("list_object_versions")
    for prefix in (V31_PREFIX, V32_PREFIX):
        for page in paginator.paginate(Bucket="__OMNI_TV2V_BUCKET__", Prefix=prefix):
            for item in page.get("Versions", []):
                key = str(item["Key"])
                if key in observed:
                    observed[key].append(str(item["VersionId"]))
            for item in page.get("DeleteMarkers", []):
                key = str(item["Key"])
                if key in observed:
                    delete_markers.add(key)
    if delete_markers:
        raise VerificationError(f"selected keys have delete markers: {sorted(delete_markers)[:5]}")
    for key, versions in observed.items():
        if versions != [str(expected[key]["version_id"])]:
            raise VerificationError(f"selected key version history differs: {key}")


def require_equal(observed: Any, expected: Any, message: str) -> None:
    if observed != expected:
        raise VerificationError(message)


def validate_metadata(value: dict[str, Any], sample: dict[str, Any]) -> None:
    sample_id = str(sample["sample_id"])
    require_equal(value.get("schema_version"), "task320-raw-clip-v31-1.0", f"metadata schema differs: {sample_id}")
    for field, expected in (
        ("task", "Task_320"),
        ("sample_id", sample_id),
        ("source_revision", SOURCE_REVISION),
        ("source_path", sample["source_path"]),
        ("source_dataset", sample["source_dataset"]),
        ("replacement_scope", sample["replacement_scope"]),
        ("target_name", sample["target_name"]),
    ):
        require_equal(value.get(field), expected, f"metadata {field} differs: {sample_id}")
    timeline = value.get("timeline") or {}
    for field in (
        "first_position",
        "last_position",
        "first_source_tick",
        "last_source_tick",
        "frame_count",
        "fps",
        "shorter_than_one_second",
    ):
        require_equal(timeline.get(field), sample.get(field), f"timeline {field} differs: {sample_id}")
    if abs(float(timeline.get("duration_seconds", -1)) - float(sample["duration_seconds"])) > 1e-8:
        raise VerificationError(f"timeline duration differs: {sample_id}")
    frame_count = int(sample["frame_count"])
    fps = float(sample["fps"])
    duration = float(sample["duration_seconds"])
    shorter = bool(sample["shorter_than_one_second"])
    if fps < 15 or frame_count < 1 or not 0 < duration <= 10:
        raise VerificationError(f"timeline bounds differ: {sample_id}")
    if shorter != (duration < 1.0) or abs(frame_count / fps - duration) > 1e-6:
        raise VerificationError(f"timeline short/duration contract differs: {sample_id}")
    source_ticks = timeline.get("source_ticks") or []
    if len(source_ticks) != frame_count or any(b <= a for a, b in zip(source_ticks, source_ticks[1:])):
        raise VerificationError(f"source ticks differ: {sample_id}")
    role_ids = timeline.get("role_frame_ids") or []
    if len(role_ids) != frame_count:
        raise VerificationError(f"role frame identities differ: {sample_id}")
    for forbidden in ("gap_compression_used", "looping_used", "duplicate_padding_used", "interpolation_used"):
        if timeline.get(forbidden):
            raise VerificationError(f"forbidden timeline operation: {sample_id}")
    input_video = value.get("input_video") or {}
    target_video = value.get("target_video") or {}
    for field in ("width", "height", "fps", "frame_count"):
        require_equal(input_video.get(field), target_video.get(field), f"Input/Target {field} differs: {sample_id}")
    if int(input_video.get("frame_count", -1)) != frame_count or abs(float(input_video.get("fps", -1)) - fps) > 1e-6:
        raise VerificationError(f"encoded timeline differs: {sample_id}")
    contract = value.get("quality_contract") or {}
    require_equal(contract.get("name"), QUALITY_CONTRACT, f"quality contract differs: {sample_id}")
    required_true = (
        "strict_residual_human_gate",
        "hand_only_and_hand_arm_scopes_distinct",
        "strict_velocity_acceleration_jerk_limits",
        "strict_robot_mask_center_area_contour_limits",
        "worst_transition_rejection",
    )
    if any(not contract.get(field) for field in required_true):
        raise VerificationError(f"quality gate flag differs: {sample_id}")
    if contract.get("pixel_interpolation") or contract.get("qpos_smoothing"):
        raise VerificationError(f"forbidden smoothing/interpolation: {sample_id}")
    quality = value.get("quality") or {}
    require_equal(quality.get("thresholds"), STRICT_THRESHOLDS, f"quality thresholds differ: {sample_id}")
    if int(quality.get("human_mask_nonempty_count", -1)) != frame_count:
        raise VerificationError(f"human mask count differs: {sample_id}")
    if int(quality.get("robot_mask_nonempty_count", -1)) != frame_count:
        raise VerificationError(f"robot mask count differs: {sample_id}")
    if int(quality.get("border_fail_count", -1)) != 0:
        raise VerificationError(f"border gate differs: {sample_id}")
    if float(quality.get("worst_removal_pct", -1)) < 95.0:
        raise VerificationError(f"residual removal differs: {sample_id}")
    if float(quality.get("worst_human_changed_pct", -1)) < 90.0:
        raise VerificationError(f"human-region change differs: {sample_id}")
    if float(quality.get("worst_unchanged_uncovered_human_pct", 101)) > 10.0:
        raise VerificationError(f"uncovered human differs: {sample_id}")
    if sample["replacement_scope"] == "hand-arm" and float(
        quality.get("worst_preserved_skin_boundary_pct", 101)
    ) > 20.0:
        raise VerificationError(f"Hand-Arm boundary differs: {sample_id}")


def verify_sample(client: Any, sample: dict[str, Any]) -> dict[str, Any]:
    uploads = validate_manifest_sample(sample, {str(sample["embodiment_id"])})
    sample_id = str(sample["sample_id"])
    is_v31 = str(sample["pool_prefix"]).startswith(V31_PREFIX)
    expected_stage = "clip-pool-v31-core" if is_v31 else "clip-pool-v32-core"
    expected_auth_key = "grant-id" if is_v31 else "authorization-id"
    expected_auth = V31_AUTHORIZATION if is_v31 else V32_AUTHORIZATION
    latest_payload: dt.datetime | None = None
    metadata_modified: dt.datetime | None = None
    metadata_value: dict[str, Any] | None = None
    inventory_lines: list[str] = []
    total_bytes = 0
    for upload in uploads:
        key = str(upload["key"])
        version_id = str(upload["version_id"])
        digest = str(upload["sha256"])
        head = client.head_object(
            Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=version_id, ChecksumMode="ENABLED"
        )
        if int(head.get("ContentLength", -1)) != int(upload["bytes"]):
            raise VerificationError(f"object bytes differ: {key}")
        if head.get("VersionId") != version_id or head.get("ServerSideEncryption") != "AES256":
            raise VerificationError(f"object version/encryption differs: {key}")
        if head.get("ChecksumType") != "FULL_OBJECT" or head.get("ChecksumSHA256") != checksum_b64(digest):
            raise VerificationError(f"object checksum differs: {key}")
        name = key.rsplit("/", 1)[-1]
        if head.get("ContentType") != EXPECTED_NAMES[name]:
            raise VerificationError(f"object content type differs: {key}")
        metadata = head.get("Metadata") or {}
        expected_metadata = {
            "sha256": digest,
            "sample-id": sample_id,
            "source-revision": SOURCE_REVISION,
            "clip-contract": QUALITY_CONTRACT,
            expected_auth_key: expected_auth,
        }
        for field, wanted in expected_metadata.items():
            if metadata.get(field) != wanted:
                raise VerificationError(f"object metadata {field} differs: {key}")
        tag_response = client.get_object_tagging(
            Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=version_id
        )
        tags = {item["Key"]: item["Value"] for item in tag_response.get("TagSet", [])}
        if tags != {"Owner": "task-owner", "Task": "Task_320", "Stage": expected_stage}:
            raise VerificationError(f"object tags differ: {key}")
        modified = head["LastModified"]
        if name == "metadata.json":
            metadata_modified = modified
            response = client.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=version_id)
            try:
                content = response["Body"].read()
            finally:
                response["Body"].close()
            if hashlib.sha256(content).hexdigest() != digest:
                raise VerificationError(f"metadata content SHA differs: {key}")
            metadata_value = json.loads(content.decode("utf-8"))
        elif latest_payload is None or modified > latest_payload:
            latest_payload = modified
        total_bytes += int(upload["bytes"])
        inventory_lines.append(f"{key}\t{version_id}\t{upload['bytes']}\t{digest}\n")
    if metadata_modified is None or latest_payload is None or metadata_modified < latest_payload:
        raise VerificationError(f"metadata-last ordering differs: {sample_id}")
    if metadata_value is None:
        raise VerificationError(f"metadata object is missing: {sample_id}")
    validate_metadata(metadata_value, sample)
    return {
        "bytes": total_bytes,
        "lines": inventory_lines,
        "short": bool(sample["shorter_than_one_second"]),
        "pool": "v3.1" if is_v31 else "v3.2",
    }


def verify(path: Path, workers: int) -> dict[str, Any]:
    import boto3
    from botocore.config import Config

    started = dt.datetime.now(dt.timezone.utc)
    manifest = load_manifest(path)
    refs = set(manifest["reference_complete_embodiment_ids"])
    samples = manifest["samples"]
    expected: dict[str, dict[str, Any]] = {}
    seen_samples: set[str] = set()
    for sample in samples:
        sample_id = str(sample.get("sample_id") or "")
        if sample_id in seen_samples:
            raise VerificationError(f"duplicate sample: {sample_id}")
        seen_samples.add(sample_id)
        for upload in validate_manifest_sample(sample, refs):
            key = str(upload["key"])
            if key in expected:
                raise VerificationError(f"duplicate object key: {key}")
            expected[key] = upload
    if len(expected) != 40000:
        raise VerificationError("selected object-key count differs")
    client = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(
            max_pool_connections=max(10, workers),
            connect_timeout=10,
            read_timeout=60,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    verify_version_history(client, expected)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(verify_sample, client, sample) for sample in samples]
        for number, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            results.append(future.result())
            if number % 250 == 0 or number == len(futures):
                print(
                    json.dumps(
                        {"status": "READBACK_PROGRESS", "verified_samples": number, "total_samples": len(futures)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
    inventory = hashlib.sha256()
    for line in sorted(line for result in results for line in result["lines"]):
        inventory.update(line.encode("utf-8"))
    completed = dt.datetime.now(dt.timezone.utc)
    return {
        "schema_version": "task320-v32-reference-complete-final-readback/1",
        "task": "Task_320",
        "status": "VERIFIED",
        "source_revision": SOURCE_REVISION,
        "quality_contract": QUALITY_CONTRACT,
        "bucket": "__OMNI_TV2V_BUCKET__",
        "manifest_identity": {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_path(path),
        },
        "selected_sample_count": len(samples),
        "selected_long_count": sum(not result["short"] for result in results),
        "selected_short_count": sum(result["short"] for result in results),
        "verified_object_count": len(expected),
        "verified_by_pool_version": {
            "v3.1": sum(result["pool"] == "v3.1" for result in results),
            "v3.2": sum(result["pool"] == "v3.2" for result in results),
        },
        "verified_payload_bytes": sum(result["bytes"] for result in results),
        "selected_object_inventory_sha256": inventory.hexdigest(),
        "exact_version_history": "one version and zero delete markers per selected key",
        "checks": [
            "exact-version-id",
            "content-length",
            "s3-full-object-sha256",
            "custom-sha256-metadata",
            "content-type",
            "aes256",
            "owner-task-stage-tags",
            "v31-grant-or-v32-authorization-header",
            "metadata-last",
            "metadata-content-sha256",
            "strict-v3.1-metadata-and-quality-contract",
            "reference-complete-no-rh5dg2",
        ],
        "video_payload_downloaded": False,
        "metadata_objects_streamed": len(samples),
        "worker_threads": workers,
        "started_at_utc": started.isoformat(),
        "completed_at_utc": completed.isoformat(),
        "elapsed_seconds": round((completed - started).total_seconds(), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("workers must be in [1, 64]")
    result = verify(args.manifest.resolve(), args.workers)
    with args.output.resolve().open("xb") as stream:
        stream.write(canonical_json(result) + b"\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
