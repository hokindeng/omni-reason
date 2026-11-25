"""Stable local and S3 access to TV2V Task 251 Final samples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SOURCE_FILES = ("input_video.mp4", "target_video.mp4", "metadata.json")
SELECTION_SCHEMA = "rv2v-task251-validation-selection/1"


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


def list_s3_sample_ids(client: Any, source_prefix: str) -> list[str]:
    bucket, prefix = parse_s3_uri(source_prefix)
    paginator = client.get_paginator("list_objects_v2")
    suffix = "/metadata.json"
    sample_ids: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for item in page.get("Contents", []):
            key = item["Key"]
            if not key.endswith(suffix):
                continue
            relative = key[len(prefix) + 1 :]
            parts = relative.split("/")
            if len(parts) == 2 and parts[1] == "metadata.json":
                sample_ids.append(parts[0])
    return sorted(sample_ids)


def list_local_sample_ids(source_root: Path) -> list[str]:
    return sorted(
        path.name
        for path in source_root.iterdir()
        if path.is_dir() and (path / "metadata.json").is_file()
    )


def load_selection_manifest(path: Path) -> dict[str, Any]:
    """Load the exact formal-Validation selection without reclassifying samples."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SELECTION_SCHEMA:
        raise ValueError(f"selection manifest must use {SELECTION_SCHEMA}")
    if manifest.get("task") != "Task_251_real_robot_cross_view_translation":
        raise ValueError("selection manifest task identity drift")
    source_count = manifest.get("source_sample_count")
    policy = manifest.get("selection_policy")
    machine_audit = manifest.get("machine_audit")
    if not isinstance(source_count, int) or source_count <= 0:
        raise ValueError("selection source_sample_count must be positive")
    if not isinstance(policy, str) or not policy:
        raise ValueError("selection policy must be non-empty")
    if not isinstance(machine_audit, dict):
        raise ValueError("selection machine_audit must be an object")
    if (
        not isinstance(machine_audit.get("sample_count"), int)
        or machine_audit["sample_count"] <= 0
        or not isinstance(machine_audit.get("run_id"), str)
        or len(machine_audit["run_id"]) != 64
        or not isinstance(machine_audit.get("receipt_sha256"), str)
        or len(machine_audit["receipt_sha256"]) != 64
    ):
        raise ValueError("selection machine_audit identity is invalid")
    samples = manifest.get("samples")
    count = manifest.get("formal_validation_sample_count")
    if not isinstance(samples, list) or not samples or count != len(samples):
        raise ValueError("selection manifest sample count differs from samples")
    sample_ids: list[str] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"selection samples[{index}] must be an object")
        sample_id = sample.get("sample_id")
        strata = sample.get("strata")
        reason = sample.get("selection_reason")
        if not isinstance(sample_id, str) or not sample_id.startswith(
            "Task_251_real_robot_cross_view_translation_"
        ):
            raise ValueError(f"selection samples[{index}].sample_id is invalid")
        if (
            not isinstance(strata, list)
            or not strata
            or strata != sorted(strata)
            or len(strata) != len(set(strata))
            or any(not isinstance(item, str) or not item for item in strata)
        ):
            raise ValueError(f"selection samples[{index}].strata is invalid")
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"selection samples[{index}].selection_reason is invalid")
        for key in ("machine_audit_ordinal", "episode_index", "source_common_frames"):
            if not isinstance(sample.get(key), int) or sample[key] < 0:
                raise ValueError(f"selection samples[{index}].{key} is invalid")
        sample_ids.append(sample_id)
    if sample_ids != sorted(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("selection sample IDs must be unique and sorted")
    ordinals = [sample["machine_audit_ordinal"] for sample in samples]
    if len(ordinals) != len(set(ordinals)) or any(
        ordinal >= machine_audit["sample_count"] for ordinal in ordinals
    ):
        raise ValueError("selection machine-audit ordinals are invalid")
    return manifest


def selected_sample_ids(manifest: dict[str, Any]) -> list[str]:
    return [sample["sample_id"] for sample in manifest["samples"]]


def _identity(key: str, head: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": key,
        "version_id": head.get("VersionId"),
        "etag": head["ETag"].strip('"'),
        "bytes": head["ContentLength"],
    }


def _head_source_objects(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    sample_id: str,
) -> dict[str, dict[str, Any]]:
    return {
        filename: _identity(
            f"{prefix}/{sample_id}/{filename}",
            client.head_object(
                Bucket=bucket,
                Key=f"{prefix}/{sample_id}/{filename}",
            ),
        )
        for filename in SOURCE_FILES
    }


def assert_s3_source_stable(
    client: Any,
    source_identity: dict[str, Any],
) -> None:
    bucket = source_identity["bucket"]
    for filename, expected in source_identity["objects"].items():
        observed = _identity(
            expected["key"],
            client.head_object(Bucket=bucket, Key=expected["key"]),
        )
        if observed != expected:
            raise RuntimeError(
                f"source object changed in flight: s3://{bucket}/{expected['key']}"
            )


def download_s3_support(
    client: Any,
    source_prefix: str,
    sample_id: str,
    destination: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Download only metadata and Target; bind all three source Final objects."""
    bucket, prefix = parse_s3_uri(source_prefix)
    destination.mkdir(parents=True, exist_ok=False)
    before = _head_source_objects(
        client,
        bucket=bucket,
        prefix=prefix,
        sample_id=sample_id,
    )
    for filename in ("metadata.json", "target_video.mp4"):
        item = before[filename]
        path = destination / filename
        client.download_file(bucket, item["key"], str(path))
        if path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"downloaded byte count differs: {filename}")
    source_identity = {
        "bucket": bucket,
        "sample_uri": f"s3://{bucket}/{prefix}/{sample_id}/",
        "objects": before,
    }
    assert_s3_source_stable(client, source_identity)
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    return metadata, source_identity, destination / "target_video.mp4"


def load_local_sample(
    source_root: Path,
    sample_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    directory = source_root / sample_id
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    objects = {
        filename: {
            "path": str((directory / filename).resolve()),
            "bytes": (directory / filename).stat().st_size,
            "sha256": sha256_file(directory / filename),
        }
        for filename in SOURCE_FILES
    }
    identity = {
        "sample_uri": f"generator://local-tv2v-task251/{sample_id}",
        "objects": objects,
    }
    return directory, metadata, identity
