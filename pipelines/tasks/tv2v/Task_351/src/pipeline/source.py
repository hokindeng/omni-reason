from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inventory(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "task-351-source-inventory/1":
        raise ValueError("unsupported source inventory schema")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source inventory is empty")
    indexes = [row.get("candidate_index") for row in sources]
    if indexes != list(range(len(sources))):
        raise ValueError("candidate indexes must be contiguous and ordered")
    for row in sources:
        required = {
            "candidate_index", "scenario", "split", "upstream_member", "relative_path",
            "s3_uri", "s3_version_id", "size_bytes", "sha256",
        }
        if set(row) != required:
            raise ValueError(f"inventory row {row.get('candidate_index')} has unexpected fields")
        if Path(row["relative_path"]).is_absolute() or ".." in Path(row["relative_path"]).parts:
            raise ValueError("relative_path must remain under the source root")
    return sources


def verify_source(path: Path, row: dict[str, Any]) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != row["size_bytes"]:
        raise ValueError(f"source size mismatch: {path}")
    if sha256_file(path) != row["sha256"]:
        raise ValueError(f"source SHA-256 mismatch: {path}")
    return path


def _parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def stage_source(row: dict[str, Any], *, source_root: Path | None, cache_root: Path | None) -> Path:
    relative = Path(row["relative_path"])
    if source_root is not None:
        return verify_source(source_root / relative, row)
    if cache_root is None:
        raise ValueError("either --source-root or --cache-root is required")
    destination = cache_root / relative
    if destination.exists():
        return verify_source(destination, row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.part-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    import boto3

    bucket, key = _parse_s3(row["s3_uri"])
    response = boto3.client("s3").get_object(
        Bucket=bucket, Key=key, VersionId=row["s3_version_id"], ChecksumMode="ENABLED",
    )
    try:
        with temporary.open("xb") as stream:
            while True:
                chunk = response["Body"].read(8 * 1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
        verify_source(temporary, row)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination
