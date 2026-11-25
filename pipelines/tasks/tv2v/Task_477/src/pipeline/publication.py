"""Create-only, exact-version S3 publication for Task_477 payloads."""

from __future__ import annotations

import base64
import hashlib
import urllib.parse
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from .config import TASK_ID
from .generation import FOUR_FILES

OWNER_TAG = "task-owner"
CONTENT_TYPES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}


def _sha256(path: Path) -> tuple[str, str]:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    digest = value.digest()
    return digest.hex(), base64.b64encode(digest).decode("ascii")


def _verify_version(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    path: Path,
    sha256: str,
    stage: str,
) -> dict[str, Any]:
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
    )
    body = response["Body"]
    digest = hashlib.sha256()
    size = 0
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    finally:
        body.close()
    if size != path.stat().st_size or digest.hexdigest() != sha256:
        raise ValueError(f"S3 exact-version readback mismatch: s3://{bucket}/{key}")
    tags = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=version_id)[
        "TagSet"
    ]
    observed_tags = {item["Key"]: item["Value"] for item in tags}
    expected_tags = {"Owner": OWNER_TAG, "Task": TASK_ID, "Stage": stage}
    if observed_tags != expected_tags:
        raise ValueError(f"S3 exact-version tags mismatch: s3://{bucket}/{key}")
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"S3 encryption mismatch: s3://{bucket}/{key}")
    if response.get("Metadata", {}).get("sha256") != sha256:
        raise ValueError(f"S3 SHA metadata mismatch: s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "uri": f"s3://{bucket}/{key}?versionId={urllib.parse.quote(version_id, safe='')}",
        "bytes": size,
        "etag": response["ETag"].strip('"'),
        "sha256": sha256,
        "checksum_sha256": response.get("ChecksumSHA256"),
        "server_side_encryption": response.get("ServerSideEncryption"),
        "tags": expected_tags,
    }


def publish_file(
    client: Any,
    *,
    path: Path,
    bucket: str,
    key: str,
    content_type: str,
    stage: str,
) -> dict[str, Any]:
    if stage not in {"Validation", "Final"}:
        raise ValueError("stage must be Validation or Final")
    if key.startswith(("/", "\\")) or ".." in Path(key).parts:
        raise ValueError("unsafe S3 key")
    sha256, checksum = _sha256(path)
    try:
        with path.open("rb") as body:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                ServerSideEncryption="AES256",
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum,
                Metadata={"sha256": sha256},
                Tagging=f"Owner={OWNER_TAG}&Task={TASK_ID}&Stage={stage}",
                IfNoneMatch="*",
            )
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"versioned {stage} bucket did not return VersionId")
        status = "created"
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"PreconditionFailed", "412"}:
            raise
        head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        version_id = head.get("VersionId")
        if not version_id:
            raise ValueError(f"existing {stage} object lacks VersionId") from exc
        status = "verified-existing"
    verified = _verify_version(
        client,
        bucket=bucket,
        key=key,
        version_id=version_id,
        path=path,
        sha256=sha256,
        stage=stage,
    )
    verified["status"] = status
    return verified


def publish_payloads(
    client: Any,
    *,
    output_root: Path,
    sample_ids: list[str],
    bucket: str,
    prefix: str,
    stage: str,
) -> list[dict[str, Any]]:
    if stage not in {"Validation", "Final"}:
        raise ValueError("stage must be Validation or Final")
    if not prefix.endswith("/") or prefix.startswith("/") or ".." in Path(prefix).parts:
        raise ValueError("unsafe S3 prefix")
    results: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        sample_dir = output_root / sample_id
        if {item.name for item in sample_dir.iterdir()} != FOUR_FILES:
            raise ValueError(f"sample is not exact four-file contract: {sample_id}")
        for name in sorted(FOUR_FILES):
            path = sample_dir / name
            key = f"{prefix}{sample_id}/{name}"
            verified = publish_file(
                client,
                path=path,
                bucket=bucket,
                key=key,
                content_type=CONTENT_TYPES[name],
                stage=stage,
            )
            verified.update({"sample_id": sample_id, "file": name})
            results.append(verified)
    return results


def publish_validation_payloads(
    client: Any,
    *,
    output_root: Path,
    sample_ids: list[str],
    bucket: str,
    prefix: str,
) -> list[dict[str, Any]]:
    return publish_payloads(
        client,
        output_root=output_root,
        sample_ids=sample_ids,
        bucket=bucket,
        prefix=prefix,
        stage="Validation",
    )
