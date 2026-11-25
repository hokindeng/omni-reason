#!/usr/bin/env python3
"""Create an exact read-only snapshot of Task 279 canonical Raw."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.multitask_design import (  # noqa: E402
    GATE_B_TASKS,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
)
from src.pipeline.multitask_full_plan import canonical_sha256  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_279_multiview_state_conditioned_robot_operation_continuation_data-pipeline/"
)
SCHEMA = "task279-canonical-raw-inventory/1"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON is not an object: {path}")
    return value


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _expected_objects(
    source_plan: dict[str, Any],
    staging_receipt: dict[str, Any],
    pilot_inventory: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    for item in source_plan["objects"]:
        relative_path = item["planned_raw_relative_path"]
        key = RAW_PREFIX + relative_path
        expected[key] = {
            "role": "trajectory_hdf5",
            "task_family": "grab_blue_tray_and_place_on_right_shelf",
            "episode_id": item["episode_id"],
            "relative_path": relative_path,
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
        }
    for item in staging_receipt["objects"]:
        key = item["s3_key"]
        if item["role"] == "trajectory_hdf5":
            relative = item["relative_path"]
            episode = next(
                spec for spec in GATE_B_TASKS if spec.task_family == item["task_family"]
            ).episode_id
            value = {
                "role": item["role"],
                "task_family": item["task_family"],
                "episode_id": episode,
                "relative_path": relative,
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
            }
        else:
            value = {
                "role": item["role"],
                "task_family": item["task_family"],
                "relative_path": item["relative_path"],
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
            }
        previous = expected.get(key)
        if previous is not None and previous != value:
            raise ValueError(f"trusted identities disagree for {key}")
        expected[key] = value
    auxiliary = [
        item
        for item in pilot_inventory["objects"]
        if item["role"] == "official_sidecar_annotation"
    ]
    if len(auxiliary) != 1:
        raise ValueError("pilot inventory must bind one aggregate annotation")
    item = auxiliary[0]
    expected[item["s3_key"]] = {
        "role": "auxiliary_aggregate_annotation",
        "generation_use": "excluded-replaced-by-eight-pinned-family-sidecars",
        "relative_path": item["relative_path"],
        "size_bytes": item["size_bytes"],
        "sha256": item["sha256"],
    }
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-source-plan", type=Path, required=True)
    parser.add_argument("--source-staging-receipt", type=Path, required=True)
    parser.add_argument("--pilot-source-inventory", type=Path, required=True)
    parser.add_argument("--aws-profile", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import boto3

    source_plan = _read_json(args.formal_source_plan)
    receipt = _read_json(args.source_staging_receipt)
    pilot = _read_json(args.pilot_source_inventory)
    expected = _expected_objects(source_plan, receipt, pilot)
    if (
        len([item for item in expected.values() if item["role"] == "trajectory_hdf5"])
        != 204
    ):
        raise ValueError("trusted inventory does not contain exactly 204 trajectories")
    if len(expected) != 213:
        raise ValueError("trusted canonical Raw inventory does not contain 213 objects")

    session = boto3.Session(profile_name=args.aws_profile)
    arn = session.client("sts").get_caller_identity()["Arn"]
    if not arn.endswith(":user/task-owner"):
        raise ValueError("read-only inventory must use the task-owner identity")
    client = session.client("s3")
    paginator = client.get_paginator("list_object_versions")
    current: dict[str, dict[str, Any]] = {}
    current_delete_markers: list[str] = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        for item in page.get("Versions", []):
            if item["IsLatest"]:
                current[item["Key"]] = item
        current_delete_markers.extend(
            item["Key"] for item in page.get("DeleteMarkers", []) if item["IsLatest"]
        )
    if current_delete_markers:
        raise ValueError("canonical Raw contains a current delete marker")
    if set(current) != set(expected):
        missing = sorted(set(expected) - set(current))
        extra = sorted(set(current) - set(expected))
        raise ValueError(f"canonical Raw keys differ: missing={missing}, extra={extra}")

    objects: list[dict[str, Any]] = []
    for key in sorted(expected):
        trusted = expected[key]
        live = current[key]
        if int(live["Size"]) != int(trusted["size_bytes"]):
            raise ValueError(f"live size differs from trusted identity: {key}")
        checksum = base64.b64encode(bytes.fromhex(trusted["sha256"])).decode("ascii")
        head = client.head_object(
            Bucket=BUCKET,
            Key=key,
            VersionId=live["VersionId"],
            ChecksumMode="ENABLED",
        )
        if head.get("ChecksumSHA256") not in (None, checksum):
            raise ValueError(f"live SHA-256 differs from trusted identity: {key}")
        objects.append(
            {
                **trusted,
                "s3_key": key,
                "s3_uri": f"s3://{BUCKET}/{key}",
                "version_id": live["VersionId"],
                "etag": str(live["ETag"]).strip('"'),
                "last_modified": live["LastModified"].isoformat(),
            }
        )
    inventory: dict[str, Any] = {
        "schema_version": SCHEMA,
        "task": {"id": "Task_279"},
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "object_count": len(objects),
        "trajectory_count": sum(item["role"] == "trajectory_hdf5" for item in objects),
        "annotation_count": sum(item["role"] != "trajectory_hdf5" for item in objects),
        "total_bytes": sum(int(item["size_bytes"]) for item in objects),
        "trajectory_bytes": sum(
            int(item["size_bytes"])
            for item in objects
            if item["role"] == "trajectory_hdf5"
        ),
        "objects": objects,
        "read_only_snapshot": True,
        "valid": True,
    }
    inventory["raw_inventory_sha256"] = canonical_sha256(inventory)
    _write_new(args.output.resolve(), inventory)
    print(
        json.dumps(
            {
                "object_count": inventory["object_count"],
                "trajectory_count": inventory["trajectory_count"],
                "trajectory_bytes": inventory["trajectory_bytes"],
                "raw_inventory_sha256": inventory["raw_inventory_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
