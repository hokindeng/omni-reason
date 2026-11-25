"""Version-bound materialization of canonical Task 627 Raw objects from S3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from .config import RAW_S3_URI, SUBSETS
from .contracts import sha256_file
from .pipeline import load_raw_manifest, publisher_relpaths
from .source import build_candidates


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _safe_destination(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or str(pure) != relative:
        raise ValueError(f"unsafe Raw object path: {relative}")
    destination = root.joinpath(*pure.parts)
    if root.resolve() not in destination.resolve().parents:
        raise ValueError(f"Raw object escapes destination: {relative}")
    return destination


def _download_versioned(s3: Any, bucket: str, key: str, version_id: str, destination: Path, expected: dict[str, Any]) -> str:
    if destination.is_file():
        if destination.stat().st_size != int(expected["bytes"]) or sha256_file(destination) != expected["sha256"]:
            raise FileExistsError(f"existing local Raw object differs: {destination}")
        return "skipped-valid"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        raise FileExistsError(temporary)
    response = s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    written = 0
    try:
        with temporary.open("xb") as handle:
            while True:
                block = response["Body"].read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
                digest.update(block)
                written += len(block)
        if written != int(expected["bytes"]) or digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"downloaded Raw object failed identity check: {key}")
        temporary.rename(destination)
    finally:
        response["Body"].close()
        if temporary.exists():
            temporary.unlink()
    return "downloaded"


def materialize_raw(
    s3: Any,
    raw_manifest_uri: str,
    raw_manifest_version_id: str,
    destination: Path,
    candidate_indices: list[int],
) -> dict[str, Any]:
    manifest_bucket, manifest_key = parse_s3_uri(raw_manifest_uri)
    manifest_response = s3.get_object(
        Bucket=manifest_bucket, Key=manifest_key, VersionId=raw_manifest_version_id
    )
    try:
        manifest_bytes = manifest_response["Body"].read()
    finally:
        manifest_response["Body"].close()
    manifest = json.loads(manifest_bytes)
    manifest_path = destination / "raw_manifest.json"
    destination.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_bytes:
        raise FileExistsError(f"existing Raw manifest differs: {manifest_path}")
    if not manifest_path.exists():
        manifest_path.write_bytes(manifest_bytes)
    manifest = load_raw_manifest(manifest_path)
    raw_bucket, raw_prefix = parse_s3_uri(RAW_S3_URI)
    if manifest_bucket != raw_bucket or not manifest_key.startswith(raw_prefix):
        raise ValueError("Raw manifest must live inside the canonical Raw prefix")
    objects = {item["path"]: item for item in manifest["objects"]}
    requested = [f"{subset}/manifest.jsonl" for subset in SUBSETS]
    actions: dict[str, str] = {}
    for relative in requested:
        item = objects.get(relative)
        if item is None:
            raise ValueError(f"Raw manifest missing {relative}")
        actions[relative] = _download_versioned(
            s3, raw_bucket, raw_prefix + relative, item["version_id"],
            _safe_destination(destination, relative), item,
        )
    candidates = build_candidates(destination)
    if candidate_indices != sorted(set(candidate_indices)) or min(candidate_indices, default=0) <= 0 or max(candidate_indices, default=0) > len(candidates):
        raise ValueError("candidate indices must be unique, increasing, and in range")
    for index in candidate_indices:
        candidate = candidates[index - 1]
        for relative in publisher_relpaths(candidate).values():
            item = objects.get(relative)
            if item is None:
                raise ValueError(f"Raw manifest missing {relative}")
            actions[relative] = _download_versioned(
                s3, raw_bucket, raw_prefix + relative, item["version_id"],
                _safe_destination(destination, relative), item,
            )
    return {
        "schema": "task627-raw-materialization-report/1",
        "raw_manifest_uri": raw_manifest_uri,
        "raw_manifest_version_id": raw_manifest_version_id,
        "candidate_indices": candidate_indices,
        "objects": len(actions),
        "actions": actions,
    }
