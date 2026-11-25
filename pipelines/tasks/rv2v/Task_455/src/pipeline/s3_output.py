"""Create-only, version-aware S3 publication for Task 455 payloads."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import boto3
from botocore.exceptions import ClientError

from core.base import validate_sample_directory

from .config import REFERENCE_PATH, TASK_ID, TASK_NAME
from .media import sha256_file


BUCKET = "__OMNI_RV2V_BUCKET__"
OWNER_TAG = "task-owner"
VALIDATION_ROOT = f"validation/{TASK_ID}_{TASK_NAME}/runs"
FINAL_PREFIX = f"final/taxonomy/{TASK_ID}_{TASK_NAME}/"
RUN_ID = re.compile(r"^[0-9a-f]{64}$")
FILE_ORDER = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    REFERENCE_PATH,
)


def derive_output_prefix(*, scope: str, generation_run_id: str | None) -> str:
    if scope == "validation":
        if generation_run_id is None or not RUN_ID.fullmatch(generation_run_id):
            raise ValueError(
                "Validation requires one lowercase 64-character generation run ID"
            )
        return f"{VALIDATION_ROOT}/{generation_run_id}/gate-b/"
    if scope == "final":
        if generation_run_id is not None:
            raise ValueError("canonical Final never includes a generation run ID")
        return FINAL_PREFIX
    raise ValueError("scope must be validation or final")


def validate_final_plan(plan: dict[str, Any]) -> None:
    expected_uri = f"s3://{BUCKET}/{FINAL_PREFIX}"
    required = {
        "workflow": "engineering-workflow/3.5.0",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "canonical_s3_prefix": expected_uri,
        "disposition": "EMPTY_CANONICAL_PREFIX",
        "existing_object_count": 0,
        "standard_write_allowed": True,
        "generation_run_id_in_final_prefix_allowed": False,
    }
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError(
            "Final prewrite plan does not authorize the exact empty canonical prefix"
        )


def _content_type(path: Path) -> str:
    return {
        ".mp4": "video/mp4",
        ".png": "image/png",
        ".txt": "text/plain; charset=utf-8",
        ".json": "application/json",
    }[path.suffix]


def _current_inventory(client, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    result = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for item in page.get("Contents", []):
            result.append({"key": item["Key"], "bytes": int(item["Size"])})
    return sorted(result, key=lambda item: item["key"])


def _version_inventory(client, prefix: str) -> dict[str, Any]:
    versions: dict[str, list[dict[str, Any]]] = {}
    delete_markers: list[dict[str, Any]] = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for item in page.get("Versions", []):
            versions.setdefault(item["Key"], []).append(
                {
                    "version_id": item["VersionId"],
                    "is_latest": bool(item["IsLatest"]),
                    "bytes": int(item["Size"]),
                }
            )
        for item in page.get("DeleteMarkers", []):
            delete_markers.append(
                {
                    "key": item["Key"],
                    "version_id": item["VersionId"],
                    "is_latest": bool(item["IsLatest"]),
                }
            )
    return {
        "versions": {key: values for key, values in sorted(versions.items())},
        "delete_markers": sorted(
            delete_markers, key=lambda item: (item["key"], item["version_id"])
        ),
    }


def _assert_create_only_history(
    history: dict[str, Any], *, allowed_keys: set[str], require_all: bool
) -> None:
    if history["delete_markers"]:
        raise ValueError("S3 output prefix contains a delete marker")
    versions = history["versions"]
    unexpected = set(versions) - allowed_keys
    if unexpected:
        raise ValueError(
            f"S3 output history contains unexpected keys: {sorted(unexpected)}"
        )
    if require_all and set(versions) != allowed_keys:
        raise ValueError("S3 output history does not contain every expected key")
    for key, entries in versions.items():
        if len(entries) != 1 or not entries[0]["is_latest"]:
            raise ValueError(
                f"S3 output key is not one create-only latest version: {key}"
            )


def _expected_local_files(
    output_root: Path, *, expected_commit: str
) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    children = sorted(output_root.iterdir(), key=lambda item: item.name)
    if not children or any(not item.is_dir() for item in children):
        raise ValueError(
            "output root must contain only non-empty canonical sample directories"
        )
    for sample in children:
        validate_sample_directory(sample, expected_commit=expected_commit)
        for filename in FILE_ORDER:
            path = sample / filename
            if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
                raise ValueError(f"sample contains an invalid payload: {path}")
            result.append((f"{sample.name}/{filename}", path))
    return result


def _readback(client, *, key: str, version_id: str, expected_path: Path, stage: str):
    expected_sha256 = sha256_file(expected_path)
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    observed_bytes = 0
    try:
        for block in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
            digest.update(block)
            observed_bytes += len(block)
    finally:
        response["Body"].close()
    if (
        observed_bytes != expected_path.stat().st_size
        or digest.hexdigest() != expected_sha256
    ):
        raise ValueError(
            f"exact-VersionId S3 readback differs from local payload: {key}"
        )
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"S3 payload is not AES256 encrypted: {key}")
    tags = client.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)
    observed_tags = {item["Key"]: item["Value"] for item in tags.get("TagSet", [])}
    expected_tags = {"Owner": OWNER_TAG, "Task": TASK_ID, "Stage": stage}
    if observed_tags != expected_tags:
        raise ValueError(f"S3 payload tags differ from the exact task contract: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": observed_bytes,
        "sha256": expected_sha256,
        "etag": str(response.get("ETag") or "").strip('"'),
        "server_side_encryption": response.get("ServerSideEncryption"),
        "tags": observed_tags,
    }


def _publish_one(client, *, key: str, path: Path, stage: str) -> dict[str, Any]:
    try:
        head = client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchKey", "NotFound"}:
            raise
        head = None
    if head is None:
        local_sha256 = sha256_file(path)
        with path.open("rb") as source:
            response = client.put_object(
                Bucket=BUCKET,
                Key=key,
                Body=source,
                ContentLength=path.stat().st_size,
                ContentType=_content_type(path),
                IfNoneMatch="*",
                Metadata={"sha256": local_sha256},
                ServerSideEncryption="AES256",
                Tagging=urlencode(
                    {"Owner": OWNER_TAG, "Task": TASK_ID, "Stage": stage}
                ),
            )
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"versioned S3 PutObject returned no VersionId: {key}")
    else:
        version_id = head.get("VersionId")
        if not version_id:
            raise ValueError(f"existing versioned S3 object has no VersionId: {key}")
    return _readback(
        client,
        key=key,
        version_id=version_id,
        expected_path=path,
        stage=stage,
    )


def publish_output_set(
    output_root: Path,
    *,
    expected_commit: str,
    scope: str,
    generation_run_id: str | None,
    final_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prefix = derive_output_prefix(scope=scope, generation_run_id=generation_run_id)
    if scope == "final":
        if final_plan is None:
            raise ValueError(
                "Final publication requires the exact trusted prewrite plan"
            )
        validate_final_plan(final_plan)
    elif final_plan is not None:
        raise ValueError("Validation publication cannot accept a Final prewrite plan")
    local_files = _expected_local_files(output_root, expected_commit=expected_commit)
    expected_keys = {prefix + relative for relative, _ in local_files}
    client = boto3.client("s3", region_name="us-east-2")
    if client.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
        raise ValueError("__OMNI_RV2V_BUCKET__ bucket versioning must be enabled")
    before = _current_inventory(client, prefix)
    before_history = _version_inventory(client, prefix)
    unexpected = {item["key"] for item in before} - expected_keys
    if unexpected:
        raise ValueError(
            f"S3 prefix contains unexpected current objects: {sorted(unexpected)}"
        )
    if scope == "final" and before:
        raise ValueError("empty-prefix Final plan drifted before publication")
    _assert_create_only_history(
        before_history,
        allowed_keys=expected_keys,
        require_all=False,
    )
    stage = "Validation" if scope == "validation" else "Final"
    objects = [
        _publish_one(client, key=prefix + relative, path=path, stage=stage)
        for relative, path in local_files
    ]
    after = _current_inventory(client, prefix)
    after_history = _version_inventory(client, prefix)
    if {item["key"] for item in after} != expected_keys:
        raise ValueError(
            "S3 output prefix does not contain exactly the expected current keys"
        )
    _assert_create_only_history(
        after_history,
        allowed_keys=expected_keys,
        require_all=True,
    )
    return {
        "schema_version": "task455-s3-output-manifest/1",
        "scope": scope,
        "s3_prefix": f"s3://{BUCKET}/{prefix}",
        "pipeline_commit": expected_commit,
        "generation_run_id": generation_run_id,
        "sample_count": len(local_files) // len(FILE_ORDER),
        "object_count": len(objects),
        "version_count": sum(
            len(entries) for entries in after_history["versions"].values()
        ),
        "delete_marker_count": len(after_history["delete_markers"]),
        "total_bytes": sum(item["bytes"] for item in objects),
        "objects": objects,
    }
