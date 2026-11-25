"""Exact-VersionId, SHA-verified materialization of the pinned Task_356 Raw subset."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

from .config import RAW_BUCKET, RAW_CONTROL_OBJECTS, RAW_OBJECTS, RAW_PREFIX


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_file(path: Path, binding: dict[str, Any]) -> None:
    if not path.is_file():
        raise ValueError(f"Raw object is missing: {path}")
    if path.stat().st_size != binding["size"]:
        raise ValueError(f"Raw byte count mismatch: {path}")
    digest = sha256_file(path)
    if digest != binding["sha256"]:
        raise ValueError(f"Raw SHA-256 mismatch: {path}")


def _download_one(
    s3: Any, relative: str, binding: dict[str, Any], destination: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = s3.get_object(
        Bucket=RAW_BUCKET,
        Key=f"{RAW_PREFIX}{relative}",
        VersionId=binding["version_id"],
    )
    if response.get("VersionId") != binding["version_id"]:
        raise ValueError(f"Raw read returned the wrong VersionId: {relative}")
    if response.get("ContentLength") != binding["size"]:
        raise ValueError(f"Raw read returned the wrong byte count: {relative}")
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".partial",
        dir=str(destination.parent),
    )
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    size = 0
    body = response["Body"]
    try:
        with os.fdopen(descriptor, "wb") as handle:
            while True:
                chunk = body.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != binding["size"] or digest.hexdigest() != binding["sha256"]:
            raise ValueError(
                f"exact-VersionId Raw read failed integrity checks: {relative}"
            )
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            _validate_file(destination, binding)
        _validate_file(destination, binding)
    finally:
        body.close()
        temp_path.unlink(missing_ok=True)


def materialize_raw(
    raw_root: Path, *, download_missing: bool, s3: Any | None = None
) -> dict[str, Any]:
    required = {**RAW_OBJECTS, **RAW_CONTROL_OBJECTS}
    missing = [relative for relative in required if not (raw_root / relative).is_file()]
    if missing and not download_missing:
        raise ValueError(
            f"required Raw objects are missing under {raw_root}: {missing}"
        )
    if missing and s3 is None:
        try:
            import boto3
        except ImportError as error:
            raise ValueError(
                "boto3 is required to materialize exact Raw objects"
            ) from error
        s3 = boto3.client("s3", region_name="us-east-2")
    for relative, binding in required.items():
        destination = raw_root / relative
        if destination.exists():
            _validate_file(destination, binding)
        else:
            _download_one(s3, relative, binding, destination)
    return {
        "required_object_count": len(required),
        "required_bytes": sum(item["size"] for item in required.values()),
        "verified": True,
        "versioned": True,
    }
