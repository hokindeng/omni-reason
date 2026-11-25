"""Fail-closed, no-overwrite S3 publication with full SHA-256 readback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError


OWNER_TAG_KEY = "Owner"
OWNER_TAG_VALUE = "task-owner"
OWNER_TAGGING = f"{OWNER_TAG_KEY}={OWNER_TAG_VALUE}"


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def s3_client(profile: str | None = None) -> Any:
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client("s3", region_name="us-east-2")


def _head(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _stream_remote_sha256(client: Any, bucket: str, key: str, version_id: str) -> str:
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    body = response["Body"]
    try:
        for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    finally:
        body.close()
    return digest.hexdigest()


def require_owner_tag(
    client: Any, bucket: str, key: str, version_id: str
) -> None:
    response = client.get_object_tagging(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
    )
    observed = [
        tag.get("Value")
        for tag in response.get("TagSet", [])
        if tag.get("Key") == OWNER_TAG_KEY
    ]
    if observed != [OWNER_TAG_VALUE]:
        raise ValueError(
            "S3 object is missing the required exact Owner tag: "
            f"s3://{bucket}/{key}?versionId={version_id}"
        )


def publish_file_no_overwrite(
    client: Any,
    *,
    path: Path,
    bucket: str,
    key: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    size = path.stat().st_size
    digest = sha256_file(path)
    expected_metadata = {**metadata, "sha256": digest}
    existing = _head(client, bucket, key)
    if existing is not None:
        existing_digest = existing.get("Metadata", {}).get("sha256")
        version_id = existing.get("VersionId")
        if (
            existing.get("ContentLength") != size
            or existing_digest != digest
            or not isinstance(version_id, str)
            or not version_id
        ):
            raise FileExistsError(
                f"refusing to overwrite mismatched S3 object: s3://{bucket}/{key}"
            )
        if _stream_remote_sha256(client, bucket, key, version_id) != digest:
            raise ValueError(
                f"existing S3 object failed SHA-256 readback: s3://{bucket}/{key}"
            )
        require_owner_tag(client, bucket, key, version_id)
        return {
            "key": key,
            "bytes": size,
            "sha256": digest,
            "version_id": version_id,
            "disposition": "skipped-identical",
        }
    try:
        with path.open("rb") as source:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=source,
                ContentLength=size,
                Metadata=expected_metadata,
                ServerSideEncryption="AES256",
                Tagging=OWNER_TAGGING,
                IfNoneMatch="*",
            )
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"PreconditionFailed", "412"}:
            raise FileExistsError(
                f"S3 object appeared concurrently; refusing overwrite: s3://{bucket}/{key}"
            ) from error
        raise
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(
            f"S3 publication did not return VersionId: s3://{bucket}/{key}"
        )
    observed = _head(client, bucket, key)
    if (
        observed is None
        or observed.get("VersionId") != version_id
        or observed.get("ContentLength") != size
        or observed.get("Metadata", {}).get("sha256") != digest
        or observed.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"S3 head readback mismatch: s3://{bucket}/{key}")
    if _stream_remote_sha256(client, bucket, key, version_id) != digest:
        raise ValueError(f"new S3 object failed SHA-256 readback: s3://{bucket}/{key}")
    require_owner_tag(client, bucket, key, version_id)
    return {
        "key": key,
        "bytes": size,
        "sha256": digest,
        "version_id": version_id,
        "disposition": "uploaded",
    }
