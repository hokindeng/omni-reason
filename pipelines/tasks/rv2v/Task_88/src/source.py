"""Stable local and exact-VersionId S3 access to TV2V Task 88 Final."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SOURCE_FILES = ("input_video.mp4", "target_video.mp4", "metadata.json")
SELECTION_SCHEMA = "rv2v-task88-validation-selection/1"
SOURCE_PREFIX = "Task_88_radar_echo_to_ground_sky_"
DESTINATION_PREFIX = "Task_88_radar_echo_and_initial_sky_to_ground_sky_"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def destination_sample_id(source_sample_id: str) -> str:
    if not source_sample_id.startswith(SOURCE_PREFIX):
        raise ValueError(f"source sample ID is not Task 88: {source_sample_id}")
    suffix = source_sample_id[len(SOURCE_PREFIX):]
    if len(suffix) != 9 or not suffix.isdigit():
        raise ValueError(f"source sample ordinal is invalid: {source_sample_id}")
    return DESTINATION_PREFIX + suffix


def load_selection_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SELECTION_SCHEMA:
        raise ValueError(f"selection manifest must use {SELECTION_SCHEMA}")
    sample_ids = manifest.get("sample_ids")
    if (
        not isinstance(sample_ids, list)
        or len(sample_ids) != 8
        or sample_ids != sorted(sample_ids)
        or len(set(sample_ids)) != 8
    ):
        raise ValueError("selection must contain eight unique sorted source sample IDs")
    for sample_id in sample_ids:
        destination_sample_id(sample_id)
    if manifest.get("formal_validation_sample_count") != len(sample_ids):
        raise ValueError("formal Validation count differs")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != len(sample_ids):
        raise ValueError("selection sample records differ")
    for source_id, sample in zip(sample_ids, samples):
        if sample.get("source_sample_id") != source_id:
            raise ValueError("selection source order differs")
        if sample.get("sample_id") != destination_sample_id(source_id):
            raise ValueError("selection destination identity differs")
        strata = sample.get("strata")
        if (
            not isinstance(strata, list) or not strata or strata != sorted(strata)
            or len(strata) != len(set(strata))
        ):
            raise ValueError("selection strata must be non-empty, sorted, and unique")
    return manifest


def selected_sample_ids(manifest: dict[str, Any]) -> list[str]:
    return manifest["sample_ids"]


def list_local_sample_ids(source_root: Path) -> list[str]:
    return sorted(
        path.name
        for path in source_root.iterdir()
        if path.is_dir() and (path / "metadata.json").is_file()
    )


def list_s3_sample_ids(client: Any, source_prefix: str) -> list[str]:
    bucket, prefix = parse_s3_uri(source_prefix)
    paginator = client.get_paginator("list_objects_v2")
    result = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for item in page.get("Contents", []):
            relative = item["Key"][len(prefix) + 1:]
            parts = relative.split("/")
            if len(parts) == 2 and parts[1] == "metadata.json":
                result.append(parts[0])
    return sorted(result)


def _head_identity(client: Any, bucket: str, key: str) -> dict[str, Any]:
    head = client.head_object(Bucket=bucket, Key=key)
    version_id = head.get("VersionId")
    if not version_id:
        raise RuntimeError(f"source object has no VersionId: s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": head["ETag"].strip('"'),
        "bytes": head["ContentLength"],
    }


def assert_s3_source_stable(client: Any, identity: dict[str, Any]) -> None:
    for expected in identity["objects"].values():
        observed = _head_identity(client, identity["bucket"], expected["key"])
        for key in ("key", "version_id", "etag", "bytes"):
            if observed[key] != expected[key]:
                raise RuntimeError(f"source changed in flight: {expected['key']}")


def download_s3_sample(
    client: Any,
    source_prefix: str,
    sample_id: str,
    destination: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    bucket, prefix = parse_s3_uri(source_prefix)
    destination.mkdir(parents=True, exist_ok=False)
    objects = {}
    for filename in SOURCE_FILES:
        key = f"{prefix}/{sample_id}/{filename}"
        identity = _head_identity(client, bucket, key)
        path = destination / filename
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=identity["version_id"],
        )
        payload = response["Body"].read()
        if len(payload) != identity["bytes"]:
            raise RuntimeError(f"source byte count differs: {filename}")
        path.write_bytes(payload)
        identity["sha256"] = hashlib.sha256(payload).hexdigest()
        objects[filename] = identity
    source_identity = {
        "bucket": bucket,
        "sample_uri": f"s3://{bucket}/{prefix}/{sample_id}/",
        "objects": objects,
    }
    assert_s3_source_stable(client, source_identity)
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    return destination, metadata, source_identity


def load_local_sample(
    source_root: Path,
    sample_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    directory = source_root / sample_id
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    objects = {
        filename: {
            "bytes": (directory / filename).stat().st_size,
            "sha256": sha256_file(directory / filename),
        }
        for filename in SOURCE_FILES
    }
    return directory, metadata, {
        "sample_uri": f"generator://local-tv2v-task88/{sample_id}",
        "objects": objects,
    }
