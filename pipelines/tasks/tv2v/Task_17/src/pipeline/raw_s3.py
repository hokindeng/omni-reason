"""Explicit, cache-backed retrieval of the verified Task 17 Raw S3 objects."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from src.pipeline.config import RAW_SPLIT_FILENAMES


class RawS3Error(RuntimeError):
    """Raised when the approved SimB Raw objects cannot be safely materialized."""


CACHE_MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RawS3Materialization:
    """Local cache details for a read-only Raw S3 retrieval."""

    raw_root: Path
    raw_uri_prefix: str
    downloaded: tuple[str, ...]
    reused: tuple[str, ...]


def normalize_s3_prefix(value: str) -> tuple[str, str, str]:
    """Return bucket, key prefix, and canonical URI for a non-empty S3 prefix."""

    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
        raise RawS3Error(f"expected an S3 prefix such as s3://bucket/path, got {value!r}")
    prefix = parsed.path.lstrip("/").rstrip("/")
    if not prefix:
        raise RawS3Error("the Raw S3 URI must include a non-empty object prefix")
    canonical_uri = f"s3://{parsed.netloc}/{prefix}"
    return parsed.netloc, prefix, canonical_uri


def _cache_manifest_path(destination: Path) -> Path:
    """Return the per-object sidecar used to bind a local cache file to Raw S3."""

    return destination.with_name(f".{destination.name}.s3-cache.json")


def _remote_identity(bucket: str, key: str, head: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the remote version fields that must match before cache reuse.

    ETags are deliberately used only as S3 object-version validators, not as a claim that they are
    portable content hashes. VersionId is preferred when the bucket exposes it. A size alone is
    never enough to establish that an existing cache file is the object currently addressed by Raw.
    """

    try:
        content_length = int(head["ContentLength"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RawS3Error(f"S3 HeadObject did not return a valid ContentLength for s3://{bucket}/{key}") from exc
    if content_length < 0:
        raise RawS3Error(f"S3 HeadObject returned a negative ContentLength for s3://{bucket}/{key}")

    identity: dict[str, Any] = {
        "schema_version": CACHE_MANIFEST_SCHEMA_VERSION,
        "bucket": bucket,
        "key": key,
        "content_length": content_length,
    }
    etag = head.get("ETag")
    if isinstance(etag, str) and etag:
        identity["etag"] = etag
    version_id = head.get("VersionId")
    if isinstance(version_id, str) and version_id:
        identity["version_id"] = version_id
    return identity


def _read_cache_manifest(path: Path) -> dict[str, Any] | None:
    """Return a sidecar only when it is valid JSON object data."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _cache_matches(destination: Path, manifest_path: Path, remote: Mapping[str, Any]) -> bool:
    """Accept a cache object only when local bytes and all available remote IDs agree."""

    if not destination.is_file() or destination.stat().st_size != remote["content_length"]:
        return False
    manifest = _read_cache_manifest(manifest_path)
    if manifest is None:
        return False
    # Size is a necessary local-corruption check, but a cache cannot be trusted unless S3 supplied
    # at least one version field to bind it to the remote object.
    if "etag" not in remote and "version_id" not in remote:
        return False
    return manifest == dict(remote)


def _write_cache_manifest(path: Path, remote: Mapping[str, Any]) -> None:
    """Atomically publish a cache sidecar after its object has been fully downloaded."""

    staging = path.with_name(f".{path.name}.staging-{uuid.uuid4().hex}")
    try:
        staging.write_text(json.dumps(dict(remote), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, path)
    except Exception:
        if staging.exists():
            staging.unlink()
        raise


def _download_pinned_object(client: Any, remote: Mapping[str, Any], destination: Path) -> None:
    """Download one object pinned to the HeadObject version when S3 exposes an identity field."""

    request: dict[str, Any] = {"Bucket": remote["bucket"], "Key": remote["key"]}
    if "version_id" in remote:
        request["VersionId"] = remote["version_id"]
    elif "etag" in remote:
        request["IfMatch"] = remote["etag"]

    response = client.get_object(**request)
    body = response.get("Body")
    if body is None:
        raise RawS3Error(f"S3 GetObject returned no body for s3://{remote['bucket']}/{remote['key']}")
    with destination.open("wb") as output:
        if hasattr(body, "iter_chunks"):
            for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
        else:
            while True:
                chunk = body.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)


def materialize_raw_s3(
    raw_s3_prefix: str,
    cache_directory: Path,
    splits: Sequence[str],
    *,
    client: Any | None = None,
) -> RawS3Materialization:
    """Download only the requested verified split files into an atomic local cache.

    Retrieval is explicitly selected by the command-line S3 mode. Existing cache files are reused
    only when their byte length plus all available S3 version fields (ETag and VersionId) match an
    atomic local sidecar. Multipart ETags are used only as remote-version validators; they are not
    represented as portable content SHA-256 checksums.
    """

    bucket, key_prefix, canonical_uri = normalize_s3_prefix(raw_s3_prefix)
    requested = tuple(splits)
    if not requested or any(split not in RAW_SPLIT_FILENAMES for split in requested):
        raise RawS3Error(f"requested splits must be drawn from {sorted(RAW_SPLIT_FILENAMES)}, got {requested}")

    if client is None:
        try:
            import boto3
        except ImportError as exc:
            raise RawS3Error("S3 Raw mode requires boto3; install requirements.txt first") from exc
        client = boto3.client("s3")

    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    reused: list[str] = []
    for split in requested:
        filename = RAW_SPLIT_FILENAMES[split]
        key = f"{key_prefix}/{filename}"
        destination = cache_directory / filename
        manifest_path = _cache_manifest_path(destination)
        try:
            head = client.head_object(Bucket=bucket, Key=key)
            remote = _remote_identity(bucket, key, head)
        except Exception as exc:
            raise RawS3Error(f"could not read metadata for {canonical_uri}/{filename}: {exc}") from exc

        if _cache_matches(destination, manifest_path, remote):
            reused.append(filename)
            continue

        staging = cache_directory / f".{filename}.download-{uuid.uuid4().hex}"
        try:
            _download_pinned_object(client, remote, staging)
            actual_bytes = staging.stat().st_size
            if actual_bytes != remote["content_length"]:
                raise RawS3Error(
                    f"downloaded {canonical_uri}/{filename} with {actual_bytes} bytes; "
                    f"expected {remote['content_length']}"
                )
            staging.replace(destination)
            _write_cache_manifest(manifest_path, remote)
        except Exception:
            if staging.exists():
                staging.unlink()
            raise
        downloaded.append(filename)

    return RawS3Materialization(
        raw_root=cache_directory,
        raw_uri_prefix=canonical_uri,
        downloaded=tuple(downloaded),
        reused=tuple(reused),
    )
