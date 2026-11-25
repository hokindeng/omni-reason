from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from .config import (
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_CHECKSUM_SHA256,
    RAW_ARCHIVE_KEY,
    RAW_ARCHIVE_SHA256,
    RAW_ARCHIVE_VERSION_ID,
    SOURCE_REVISION,
)
from .inventory import sha256_file


def _validate_head(head: dict[str, Any]) -> None:
    if head.get("VersionId") != RAW_ARCHIVE_VERSION_ID:
        raise ValueError("Raw archive VersionId mismatch")
    if head.get("ContentLength") != RAW_ARCHIVE_BYTES:
        raise ValueError("Raw archive S3 byte count mismatch")
    if head.get("ChecksumSHA256") != RAW_ARCHIVE_CHECKSUM_SHA256:
        raise ValueError("Raw archive S3 checksum mismatch")
    if head.get("ChecksumType") != "COMPOSITE":
        raise ValueError("Raw archive S3 checksum type mismatch")
    metadata = head.get("Metadata", {})
    expected = {
        "owner": "task-owner",
        "task": "Task_290",
        "source-revision": SOURCE_REVISION,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Raw archive S3 metadata mismatch")


def ensure_raw_archive(destination: Path) -> dict[str, Any]:
    """Create the fixed-version local Raw archive only when it is absent."""
    if destination.exists():
        if destination.stat().st_size != RAW_ARCHIVE_BYTES:
            raise ValueError("existing local Raw archive byte count mismatch")
        if sha256_file(destination) != RAW_ARCHIVE_SHA256:
            raise ValueError("existing local Raw archive SHA-256 mismatch")
        return {"status": "reused", "path": str(destination)}

    import boto3

    s3 = boto3.client("s3", region_name="us-east-2")
    head = s3.head_object(
        Bucket="__OMNI_TV2V_BUCKET__",
        Key=RAW_ARCHIVE_KEY,
        VersionId=RAW_ARCHIVE_VERSION_ID,
        ChecksumMode="ENABLED",
    )
    _validate_head(head)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        s3.download_file(
            "__OMNI_TV2V_BUCKET__",
            RAW_ARCHIVE_KEY,
            str(temporary),
            ExtraArgs={"VersionId": RAW_ARCHIVE_VERSION_ID},
        )
        if temporary.stat().st_size != RAW_ARCHIVE_BYTES:
            raise ValueError("downloaded Raw archive byte count mismatch")
        if sha256_file(temporary) != RAW_ARCHIVE_SHA256:
            raise ValueError("downloaded Raw archive SHA-256 mismatch")
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "status": "downloaded",
        "path": str(destination),
        "version_id": head["VersionId"],
        "checksum_sha256": head["ChecksumSHA256"],
    }
