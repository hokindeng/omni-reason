"""Create-only version-aware publication helpers for Task 241 Final."""

from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import FINAL_URI
from .full import OUTPUT_FILES, sha256_file


def parse_s3_uri(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("expected a non-root s3:// URI")
    return parsed.netloc, parsed.path.strip("/")


def validate_final_prefix(value: str) -> tuple[str, str]:
    observed = parse_s3_uri(value)
    expected = parse_s3_uri(FINAL_URI)
    if observed != expected:
        raise ValueError("destination must be the canonical Task 241 Final prefix")
    return observed


def _not_found(error: Exception) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {
        "404",
        "NoSuchKey",
        "NotFound",
    }


def _head_if_exists(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except Exception as error:
        if _not_found(error):
            return None
        raise


def _stream_sha256(body: Any) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _expected_identity(path: Path) -> tuple[int, str]:
    return path.stat().st_size, sha256_file(path)


def _verify_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
    head: dict[str, Any],
) -> dict[str, Any]:
    expected_bytes, expected_sha = _expected_identity(path)
    if (
        head.get("ContentLength") != expected_bytes
        or head.get("Metadata", {}).get("sha256") != expected_sha
        or not head.get("ChecksumSHA256")
        or not head.get("VersionId")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise RuntimeError(f"Final object identity differs: {key}")
    response = client.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    if (
        response.get("VersionId") != head["VersionId"]
        or response.get("ChecksumSHA256") != head["ChecksumSHA256"]
        or _stream_sha256(response["Body"]) != expected_sha
    ):
        raise RuntimeError(f"Final object bytes differ: {key}")
    return {
        "relative": key,
        "bytes": expected_bytes,
        "sha256": expected_sha,
        "etag": head["ETag"],
        "checksum_sha256": head["ChecksumSHA256"],
        "version_id": head["VersionId"],
    }


def publish_sample(
    client: Any,
    *,
    sample_root: Path,
    destination_prefix: str,
) -> dict[str, Any]:
    bucket, prefix = validate_final_prefix(destination_prefix)
    existing: dict[str, dict[str, Any]] = {}
    for relative in OUTPUT_FILES:
        key = f"{prefix}/{sample_root.name}/{relative}"
        head = _head_if_exists(client, bucket, key)
        if head is not None:
            existing[relative] = head

    # Prove the complete pre-existing partial state before adding any missing
    # object. This prevents a late divergent object from being discovered only
    # after the retry has already mutated Final.
    verified_existing: dict[str, dict[str, Any]] = {}
    for relative, head in existing.items():
        path = sample_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"canonical sample object is absent: {path}")
        key = f"{prefix}/{sample_root.name}/{relative}"
        verified_existing[relative] = _verify_object(
            client,
            bucket=bucket,
            key=key,
            path=path,
            head=head,
        )

    records: list[dict[str, Any]] = []
    for relative in OUTPUT_FILES:
        path = sample_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"canonical sample object is absent: {path}")
        key = f"{prefix}/{sample_root.name}/{relative}"
        if relative in verified_existing:
            record = verified_existing[relative]
        else:
            digest = sha256_file(path)
            content_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
            if relative == "metadata.json":
                content_type = "application/json"
            elif relative == "prompt.txt":
                content_type = "text/plain; charset=utf-8"
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=body,
                    ContentType=content_type,
                    Metadata={"sha256": digest},
                    ChecksumAlgorithm="SHA256",
                    IfNoneMatch="*",
                )
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            record = _verify_object(
                client,
                bucket=bucket,
                key=key,
                path=path,
                head=head,
            )
        record["relative"] = f"{sample_root.name}/{relative}"
        records.append(record)
    return {
        "resumed": bool(existing),
        "preexisting_object_count": len(existing),
        "objects": records,
        "payload_bytes": sum(record["bytes"] for record in records),
    }
