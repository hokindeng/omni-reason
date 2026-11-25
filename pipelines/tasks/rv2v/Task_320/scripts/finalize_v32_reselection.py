#!/usr/bin/env python3
"""Create-only seal the exact Task320 v3.2 Reference-complete Raw population."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import boto3
from botocore.config import Config

from build_v32_final_population import build, canonical_json, sha256_path
from verify_v32_final_population import verify


BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
TASK = "Task_320"
SOURCE_REVISION = "7371e5fbaff39a78f74df253af790f737657fedd"
QUALITY_CONTRACT = "strict-local-quality-segmentation-v3.1"
AUTHORIZATION_ID = "owner-task-owner-task320-v32-71183108"
CONTROL_PREFIX = (
    "raw/taxonomy/Task_320_urdf_conditioned_egocentric_"
    "human_to_robot_video_editing_data-pipeline/_control/2026-08-29/"
    "clip-pool-v32-reference-complete-reselection-r1"
)
RUN_ROOT = Path("/opt/task320/gate-b/2026-08-29/v32-finalization-r1")
PLAN = Path("/opt/task320/gate-b/2026-08-29/v32-reselection-r4/plan.json")
JOURNAL = Path("/opt/task320/gate-b/2026-08-29/v32-materialization-r1/journal.jsonl")
PREFLIGHT = Path("/opt/task320/gate-b/2026-08-29/v32-materialization-r1/preflight-r2.json")
MATERIALIZATION_STATUS = Path(
    "/opt/task320/gate-b/2026-08-29/v32-materialization-r1/status.json"
)
EXPECTED_INPUT_HASHES = {
    PLAN: "8f161ee25f973d68485c1e1bc21827614ee119a39700aade2cfd670479b2236c",
    JOURNAL: "b87247e97e69480702be7153cf08759763f1737fd26d4c20b0538cdf419dbd7b",
    PREFLIGHT: "9aaaa871f7fae297667b999ff42b9f16e5752a516ef70f6b5012a0fd2513a153",
}
KEYS = {
    "plan": f"{CONTROL_PREFIX}/inputs/reselection-plan.json",
    "journal": f"{CONTROL_PREFIX}/inputs/materialization-journal.jsonl",
    "preflight": f"{CONTROL_PREFIX}/inputs/destination-preflight.json",
    "manifest": f"{CONTROL_PREFIX}/final/final-population.json",
    "readback": f"{CONTROL_PREFIX}/final/readback.json",
    "seal": f"{CONTROL_PREFIX}/final/seal.json",
}


class FinalizationError(RuntimeError):
    """The create-only finalization contract is not satisfied."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def checksum_b64(digest: str) -> str:
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def exact_history(client: Any, key: str) -> tuple[list[str], list[str]]:
    versions: list[str] = []
    markers: list[str] = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=key):
        versions.extend(
            str(item["VersionId"])
            for item in page.get("Versions", [])
            if item.get("Key") == key
        )
        markers.extend(
            str(item["VersionId"])
            for item in page.get("DeleteMarkers", [])
            if item.get("Key") == key
        )
    return versions, markers


def object_tags(client: Any, key: str, version_id: str) -> dict[str, str]:
    value = client.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)
    return {item["Key"]: item["Value"] for item in value.get("TagSet", [])}


def verify_spec(
    client: Any,
    spec: dict[str, Any],
    *,
    stage: str,
    metadata: dict[str, str],
) -> None:
    key = str(spec["key"])
    version_id = str(spec["version_id"])
    versions, markers = exact_history(client, key)
    if versions != [version_id] or markers:
        raise FinalizationError(f"control object version history differs: {key}")
    head = client.head_object(
        Bucket=BUCKET, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
    )
    if int(head.get("ContentLength", -1)) != int(spec["bytes"]):
        raise FinalizationError(f"control object bytes differ: {key}")
    if head.get("ServerSideEncryption") != "AES256" or head.get("VersionId") != version_id:
        raise FinalizationError(f"control object version/encryption differs: {key}")
    if head.get("ChecksumType") != "FULL_OBJECT" or head.get("ChecksumSHA256") != checksum_b64(str(spec["sha256"])):
        raise FinalizationError(f"control object checksum differs: {key}")
    expected_metadata = {
        "sha256": str(spec["sha256"]),
        "source-revision": SOURCE_REVISION,
        "quality-contract": QUALITY_CONTRACT,
        "authorization-id": AUTHORIZATION_ID,
        **metadata,
    }
    observed_metadata = head.get("Metadata") or {}
    for field, expected in expected_metadata.items():
        if observed_metadata.get(field) != expected:
            raise FinalizationError(f"control object metadata {field} differs: {key}")
    if object_tags(client, key, version_id) != {
        "Owner": "task-owner",
        "Task": TASK,
        "Stage": stage,
    }:
        raise FinalizationError(f"control object tags differ: {key}")


def put_or_verify(
    client: Any,
    *,
    path: Path,
    key: str,
    content_type: str,
    stage: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = sha256_path(path)
    spec: dict[str, Any] = {
        "key": key,
        "bytes": path.stat().st_size,
        "sha256": digest,
    }
    versions, markers = exact_history(client, key)
    if markers or len(versions) > 1:
        raise FinalizationError(f"control destination has collision history: {key}")
    if versions:
        spec["version_id"] = versions[0]
        verify_spec(client, spec, stage=stage, metadata=metadata)
        return spec
    full_metadata = {
        "sha256": digest,
        "source-revision": SOURCE_REVISION,
        "quality-contract": QUALITY_CONTRACT,
        "authorization-id": AUTHORIZATION_ID,
        **metadata,
    }
    with path.open("rb") as body:
        response = client.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=body,
            ContentType=content_type,
            ServerSideEncryption="AES256",
            ChecksumAlgorithm="SHA256",
            Metadata=full_metadata,
            Tagging=urlencode({"Owner": "task-owner", "Task": TASK, "Stage": stage}),
            IfNoneMatch="*",
        )
    spec["version_id"] = str(response["VersionId"])
    verify_spec(client, spec, stage=stage, metadata=metadata)
    return spec


def validate_inputs() -> None:
    for path, expected in EXPECTED_INPUT_HASHES.items():
        if not path.is_file() or sha256_path(path) != expected:
            raise FinalizationError(f"v3.2 input identity differs: {path}")
    status = json.loads(MATERIALIZATION_STATUS.read_text(encoding="utf-8"))
    if status != {
        "schema_version": "task320-v32-materialization-status/1",
        "outcome": "complete",
        "exit_code": 0,
        "updated_at_utc": "2026-08-28T22:43:53Z",
        "authorization_id": AUTHORIZATION_ID,
        "journal_bytes": JOURNAL.stat().st_size,
        "journal_sha256": EXPECTED_INPUT_HASHES[JOURNAL],
    }:
        raise FinalizationError("materialization terminal status differs")


def ensure_local_outputs() -> tuple[Path, Path]:
    manifest_path = RUN_ROOT / "final-population.json"
    expected_manifest = build(PLAN, JOURNAL)
    expected_bytes = canonical_json(expected_manifest) + b"\n"
    if manifest_path.exists():
        if manifest_path.read_bytes() != expected_bytes:
            raise FinalizationError("existing local final manifest differs")
    else:
        with manifest_path.open("xb") as stream:
            stream.write(expected_bytes)
    readback_path = RUN_ROOT / "readback.json"
    if readback_path.exists():
        readback = json.loads(readback_path.read_text(encoding="utf-8"))
        if (
            readback.get("status") != "VERIFIED"
            or readback.get("manifest_identity", {}).get("sha256") != sha256_path(manifest_path)
            or int(readback.get("verified_object_count", -1)) != 40000
        ):
            raise FinalizationError("existing local readback differs")
    else:
        readback = verify(manifest_path, workers=32)
        with readback_path.open("xb") as stream:
            stream.write(canonical_json(readback) + b"\n")
    return manifest_path, readback_path


def validate_prefix_shape(client: Any, allowed_keys: set[str]) -> None:
    observed: set[str] = set()
    markers: list[str] = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{CONTROL_PREFIX}/"):
        observed.update(str(item["Key"]) for item in page.get("Versions", []))
        markers.extend(str(item["Key"]) for item in page.get("DeleteMarkers", []))
    if markers or not observed <= allowed_keys:
        raise FinalizationError(
            f"v3.2 control prefix has unknown history: keys={sorted(observed - allowed_keys)} markers={markers[:5]}"
        )


def main() -> int:
    RUN_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    validate_inputs()
    client = boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            max_pool_connections=40,
            connect_timeout=10,
            read_timeout=60,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    validate_prefix_shape(client, set(KEYS.values()))
    manifest_path, readback_path = ensure_local_outputs()
    common_metadata = {"reselection-plan-sha256": EXPECTED_INPUT_HASHES[PLAN]}
    input_specs = {
        "reselection_plan": put_or_verify(
            client,
            path=PLAN,
            key=KEYS["plan"],
            content_type="application/json",
            stage="v32-reselection-plan",
            metadata=common_metadata,
        ),
        "materialization_journal": put_or_verify(
            client,
            path=JOURNAL,
            key=KEYS["journal"],
            content_type="application/x-ndjson",
            stage="v32-materialization-journal",
            metadata=common_metadata,
        ),
        "destination_preflight": put_or_verify(
            client,
            path=PREFLIGHT,
            key=KEYS["preflight"],
            content_type="application/json",
            stage="v32-destination-preflight",
            metadata=common_metadata,
        ),
    }
    manifest_spec = put_or_verify(
        client,
        path=manifest_path,
        key=KEYS["manifest"],
        content_type="application/json",
        stage="v32-final-manifest",
        metadata=common_metadata,
    )
    readback_spec = put_or_verify(
        client,
        path=readback_path,
        key=KEYS["readback"],
        content_type="application/json",
        stage="v32-final-readback",
        metadata={
            **common_metadata,
            "final-manifest-sha256": manifest_spec["sha256"],
        },
    )
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    seal_path = RUN_ROOT / "seal.json"
    if not seal_path.exists():
        seal = {
            "schema_version": "task320-v32-reference-complete-final-seal/1",
            "task": TASK,
            "status": "SEALED",
            "source_revision": SOURCE_REVISION,
            "quality_contract": QUALITY_CONTRACT,
            "authorization_used": AUTHORIZATION_ID,
            "selected_sample_count": 10000,
            "selected_long_count": 7574,
            "selected_short_count": 2426,
            "payload_object_count": 40000,
            "reference_complete_embodiment_count": 19,
            "removed_rh5dg2_sample_count": 710,
            "inputs": input_specs,
            "final_manifest": manifest_spec,
            "readback": readback_spec,
            "selected_object_inventory_sha256": readback[
                "selected_object_inventory_sha256"
            ],
            "verified_payload_bytes": readback["verified_payload_bytes"],
            "video_payload_downloaded_to_controller": False,
            "video_payload_downloaded_to_local_mac": False,
            "sealed_at_utc": utc_now(),
        }
        with seal_path.open("xb") as stream:
            stream.write(canonical_json(seal) + b"\n")
    seal_spec = put_or_verify(
        client,
        path=seal_path,
        key=KEYS["seal"],
        content_type="application/json",
        stage="v32-final-seal",
        metadata={
            **common_metadata,
            "final-manifest-sha256": manifest_spec["sha256"],
            "readback-sha256": readback_spec["sha256"],
        },
    )
    validate_prefix_shape(client, set(KEYS.values()))
    versions: dict[str, list[str]] = {}
    markers: list[str] = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{CONTROL_PREFIX}/"):
        for item in page.get("Versions", []):
            versions.setdefault(str(item["Key"]), []).append(str(item["VersionId"]))
        markers.extend(str(item["Key"]) for item in page.get("DeleteMarkers", []))
    if set(versions) != set(KEYS.values()) or any(len(items) != 1 for items in versions.values()) or markers:
        raise FinalizationError("terminal v3.2 control inventory differs")
    print(
        json.dumps(
            {
                "status": "SEALED",
                "selected_sample_count": 10000,
                "payload_object_count": 40000,
                "inputs": input_specs,
                "final_manifest": manifest_spec,
                "readback": readback_spec,
                "seal": seal_spec,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
