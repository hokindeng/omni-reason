"""Create-only, exact-version Task_364 Validation publication."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

from botocore.exceptions import ClientError
from core import validate_sample_directory

from .config import GATE_B_INDICES as CONFIG_GATE_B_INDICES, TASK_ID, TASK_NAME
from .pipeline import PAYLOAD_RELATIVE_PATHS, UAVDTTrajectoryPipeline
from .source import sha256_file


PREFIX_PATTERN = re.compile(
    r"^validation/Task_364_aerial_vehicle_trajectory_overlay/"
    r"runs/(?P<run_id>[0-9a-f]{64})/gate-b/$"
)
CONTENT_TYPES = {
    "input_video.mp4": "video/mp4",
    "reference/query_markers.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}
REQUIRED_TAGS = {"Owner": "task-owner", "Task": TASK_ID, "Stage": "gate-b"}
GATE_B_INDICES = list(CONFIG_GATE_B_INDICES)


def parse_prefix(uri: str) -> tuple[str, str, str]:
    parsed = urlparse(uri)
    key_prefix = parsed.path.lstrip("/")
    match = PREFIX_PATTERN.fullmatch(key_prefix)
    if parsed.scheme != "s3" or parsed.netloc != "__OMNI_RV2V_BUCKET__" or match is None:
        raise ValueError("Validation prefix is outside the canonical Task_364 namespace")
    return parsed.netloc, key_prefix, match.group("run_id")


def _head_or_none(client: Any, *, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _verify_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    expected_sha256: str,
    expected_size: int,
    version_id: str,
) -> dict[str, Any]:
    request = {"Bucket": bucket, "Key": key, "VersionId": version_id}
    head = client.head_object(**request)
    tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**request).get("TagSet", [])
    }
    body = client.get_object(**request)["Body"]
    digest = hashlib.sha256()
    observed_size = 0
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b""):
            digest.update(chunk)
            observed_size += len(chunk)
    finally:
        body.close()
    if (
        int(head.get("ContentLength", -1)) != expected_size
        or observed_size != expected_size
        or digest.hexdigest() != expected_sha256
        or head.get("Metadata", {}).get("sha256") != expected_sha256
        or head.get("ServerSideEncryption") != "AES256"
        or any(tags.get(name) != value for name, value in REQUIRED_TAGS.items())
    ):
        raise ValueError(f"Validation exact-version readback differs: s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": str(head.get("ETag", "")).strip('"'),
        "sha256": expected_sha256,
        "size_bytes": expected_size,
    }


def publish_validation(
    *,
    output_root: Path,
    s3_prefix: str,
    expected_commit: str,
    machine_report: dict[str, Any],
    client: Any,
) -> dict[str, Any]:
    bucket, key_prefix, run_id = parse_prefix(s3_prefix)
    expected_sample_ids = [
        UAVDTTrajectoryPipeline.sample_id(index) for index in GATE_B_INDICES
    ]
    required_report = {
        "schema": "task364-rv2v-gate-b-machine-report/1",
        "valid": True,
        "pipeline_commit": expected_commit,
        "generation_run_id": run_id,
        "candidate_indices": GATE_B_INDICES,
        "sample_ids": expected_sample_ids,
        "payload_count": 40,
        "zero_write_resume": True,
        "byte_identical_reproduction": True,
        "annotation_bound_enforced": True,
        "all_candidates_have_annotations": True,
    }
    for name, value in required_report.items():
        if machine_report.get(name) != value:
            raise ValueError(f"machine report mismatch: {name}")
    hashes = machine_report.get("payload_sha256")
    if not isinstance(hashes, dict) or len(hashes) != 40:
        raise ValueError("machine report must bind exactly 40 payload hashes")
    observed_sample_ids = sorted(item.name for item in output_root.iterdir())
    if observed_sample_ids != sorted(expected_sample_ids):
        raise ValueError("Validation output differs from the frozen eight sample IDs")

    objects = []
    created_count = 0
    verified_existing_count = 0
    for sample_id in expected_sample_ids:
        sample = output_root / sample_id
        if not sample.is_dir():
            raise ValueError(f"missing Validation sample: {sample_id}")
        validate_sample_directory(sample, expected_commit=expected_commit)
        for relative_path in PAYLOAD_RELATIVE_PATHS:
            local = sample / relative_path
            if not local.is_file() or local.is_symlink() or local.stat().st_size <= 0:
                raise ValueError(
                    f"missing canonical Validation payload: {sample_id}/{relative_path}"
                )
            digest = sha256_file(local)
            if hashes.get(f"{sample_id}/{relative_path}") != digest:
                raise ValueError(
                    f"machine-report payload hash mismatch: {sample_id}/{relative_path}"
                )
            size = local.stat().st_size
            key = f"{key_prefix}{sample_id}/{relative_path}"
            head = _head_or_none(client, bucket=bucket, key=key)
            if head is None:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=local.read_bytes(),
                    ContentType=CONTENT_TYPES[relative_path],
                    ServerSideEncryption="AES256",
                    Metadata={"sha256": digest, "generation-run-id": run_id},
                    Tagging=urlencode(REQUIRED_TAGS),
                    IfNoneMatch="*",
                )
                version_id = response.get("VersionId")
                status = "created"
                created_count += 1
            else:
                version_id = head.get("VersionId")
                status = "verified-existing"
                verified_existing_count += 1
            if not isinstance(version_id, str) or not version_id:
                raise ValueError(f"Validation object has no VersionId: {key}")
            objects.append(
                {
                    **_verify_object(
                        client,
                        bucket=bucket,
                        key=key,
                        expected_sha256=digest,
                        expected_size=size,
                        version_id=version_id,
                    ),
                    "sample_id": sample_id,
                    "relative_path": relative_path,
                    "status": status,
                }
            )
    return {
        "schema": "task364-rv2v-validation-publication/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "generation_run_id": run_id,
        "s3_prefix": s3_prefix,
        "expected_commit": expected_commit,
        "sample_count": 8,
        "payload_object_count": 40,
        "payload_bytes": sum(item["size_bytes"] for item in objects),
        "created_count": created_count,
        "verified_existing_count": verified_existing_count,
        "objects": objects,
    }
