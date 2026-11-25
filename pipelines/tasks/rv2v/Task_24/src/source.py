"""Frozen Raw inventory and versioned S3 access for Task 24."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from src.config import (
    EXPECTED_FULL_UNITS,
    FULL_SELECTION_SCHEMA,
    RAW_BUCKET,
    RAW_PREFIX,
    SAMPLE_ID_DIGITS,
    SELECTION_SCHEMA,
    SOURCE_INVENTORY_SHA256,
    SOURCE_OBJECT_COUNT,
    TASK_NAME,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _digest_sample(repo_id: str, revision: str, episode_index: int) -> str:
    source = f"{repo_id}@{revision}:{episode_index}".encode("utf-8")
    return hashlib.sha256(source).hexdigest()[:12]


def canonical_sample_id(canonical_index: int) -> str:
    if (
        not isinstance(canonical_index, int)
        or isinstance(canonical_index, bool)
        or not 0 <= canonical_index < EXPECTED_FULL_UNITS
    ):
        raise ValueError("canonical sample index is outside the frozen Full range")
    return f"Task_24_{TASK_NAME}_{canonical_index:0{SAMPLE_ID_DIGITS}d}"


def load_selection_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return validate_selection_manifest(manifest)


def _validate_samples(
    samples: Any,
    *,
    expected_count: int,
    require_complete_index_range: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(samples, list) or len(samples) != expected_count:
        raise ValueError(f"generation manifest must contain exactly {expected_count} samples")

    sample_ids: list[str] = []
    for index, sample in enumerate(samples):
        required = {
            "sample_id",
            "canonical_index",
            "repo_id",
            "revision",
            "episode_index",
            "episode_length",
            "strata",
            "selection_reason",
            "input",
            "target",
        }
        if not isinstance(sample, dict) or set(sample) != required:
            raise ValueError(f"selection samples[{index}] fields are invalid")
        if not sample["repo_id"].startswith("RoboCOIN/Airbot_MMK2_"):
            raise ValueError(f"selection samples[{index}] repository is invalid")
        if len(sample["revision"]) != 40:
            raise ValueError(f"selection samples[{index}] revision is invalid")
        if (
            not isinstance(sample["episode_index"], int)
            or sample["episode_index"] < 0
            or not isinstance(sample["episode_length"], int)
            or sample["episode_length"] < 2
        ):
            raise ValueError(f"selection samples[{index}] episode identity is invalid")
        canonical_index = sample["canonical_index"]
        expected_id = canonical_sample_id(canonical_index)
        if sample["sample_id"] != expected_id:
            raise ValueError(f"selection samples[{index}] sample ID is not canonical")
        strata = sample["strata"]
        if (
            not isinstance(strata, list)
            or not strata
            or strata != sorted(strata)
            or len(strata) != len(set(strata))
            or any(not isinstance(item, str) or not item for item in strata)
        ):
            raise ValueError(f"selection samples[{index}] strata are invalid")
        if not isinstance(sample["selection_reason"], str) or not sample["selection_reason"]:
            raise ValueError(f"selection samples[{index}] reason is invalid")
        for role, view in (("input", "cam_front_rgb"), ("target", "cam_head_rgb")):
            media = sample[role]
            if not isinstance(media, dict) or set(media) != {"path", "bytes", "sha256"}:
                raise ValueError(f"selection samples[{index}].{role} fields are invalid")
            expected_suffix = f"episode_{sample['episode_index']:06d}.mp4"
            if view not in media["path"] or not media["path"].endswith(expected_suffix):
                raise ValueError(f"selection samples[{index}].{role} path is invalid")
            if not isinstance(media["bytes"], int) or media["bytes"] <= 0:
                raise ValueError(f"selection samples[{index}].{role} bytes are invalid")
            if (
                not isinstance(media["sha256"], str)
                or len(media["sha256"]) != 64
                or any(character not in "0123456789abcdef" for character in media["sha256"])
            ):
                raise ValueError(f"selection samples[{index}].{role} SHA is invalid")
        sample_ids.append(sample["sample_id"])
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("selection sample IDs must be unique")
    canonical_indices = [sample["canonical_index"] for sample in samples]
    if len(canonical_indices) != len(set(canonical_indices)):
        raise ValueError("selection canonical indices must be unique")
    if require_complete_index_range:
        if canonical_indices != list(range(EXPECTED_FULL_UNITS)):
            raise ValueError("Full canonical indices must be complete, consecutive, and sorted")
        if sample_ids != sorted(sample_ids):
            raise ValueError("Full sample IDs must be sorted")
    return samples


def _validate_common_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("task") != f"Task_24_{TASK_NAME}":
        raise ValueError("selection task identity drift")
    if manifest.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("selection source inventory drift")
    if manifest.get("source_full_unit_count") != EXPECTED_FULL_UNITS:
        raise ValueError("selection Full-unit count drift")
    if not isinstance(manifest.get("selection_policy"), str):
        raise ValueError("selection policy must be a string")


def validate_selection_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != SELECTION_SCHEMA:
        raise ValueError(f"selection manifest must use {SELECTION_SCHEMA}")
    _validate_common_manifest(manifest)
    samples = manifest.get("samples")
    if manifest.get("formal_validation_sample_count") != 8:
        raise ValueError("formal Validation must contain exactly eight samples")
    validated = _validate_samples(samples, expected_count=8)
    all_strata: list[str] = []
    for sample in validated:
        all_strata.extend(sample["strata"])
    if len(all_strata) != 8 or len(set(all_strata)) != 8:
        raise ValueError("formal Validation must cover eight unique strata")
    return manifest


def validate_full_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != FULL_SELECTION_SCHEMA:
        raise ValueError(f"Full manifest must use {FULL_SELECTION_SCHEMA}")
    _validate_common_manifest(manifest)
    if manifest.get("full_sample_count") != EXPECTED_FULL_UNITS:
        raise ValueError("Full manifest sample count drift")
    _validate_samples(
        manifest.get("samples"),
        expected_count=EXPECTED_FULL_UNITS,
        require_complete_index_range=True,
    )
    return manifest


def load_full_manifest(path: Path) -> dict[str, Any]:
    return validate_full_manifest(json.loads(path.read_text(encoding="utf-8")))


def load_generation_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    schema = manifest.get("schema_version")
    if schema == SELECTION_SCHEMA:
        return validate_selection_manifest(manifest)
    if schema == FULL_SELECTION_SCHEMA:
        return validate_full_manifest(manifest)
    raise ValueError("unsupported Task 24 generation manifest schema")


def download_raw_provenance(client: Any, raw_prefix: str, destination: Path) -> dict[str, Path]:
    bucket, prefix = parse_s3_uri(raw_prefix)
    if bucket != RAW_BUCKET or prefix != RAW_PREFIX:
        raise ValueError("raw prefix differs from the frozen Task 24 prefix")
    destination.mkdir(parents=True, exist_ok=False)
    names = (
        "source-repositories.jsonl",
        "source-inventory.jsonl",
        "source-inventory-summary.json",
        "mirror-receipts.jsonl",
        "raw-audit-summary.json",
    )
    result: dict[str, Path] = {}
    for name in names:
        key = f"{prefix}/_provenance/{name}"
        path = destination / name
        client.download_file(bucket, key, str(path))
        result[name] = path
    if sha256_file(result["source-inventory.jsonl"]) != SOURCE_INVENTORY_SHA256:
        raise RuntimeError("downloaded source inventory SHA-256 differs")
    audit = json.loads(result["raw-audit-summary.json"].read_text(encoding="utf-8"))
    if audit.get("pass") is not True:
        raise RuntimeError("Task 24 Raw audit is not PASS")
    return result


def frozen_maps(
    inventory_path: Path,
    receipts_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    inventory_rows = load_jsonl(inventory_path)
    receipt_rows = load_jsonl(receipts_path)
    inventory = {row["s3_key"]: row for row in inventory_rows}
    receipts = {row["s3_key"]: row for row in receipt_rows}
    if len(inventory_rows) != SOURCE_OBJECT_COUNT or len(inventory) != SOURCE_OBJECT_COUNT:
        raise RuntimeError("source inventory count or uniqueness differs")
    if len(receipt_rows) != SOURCE_OBJECT_COUNT or len(receipts) != SOURCE_OBJECT_COUNT:
        raise RuntimeError("mirror receipt count or uniqueness differs")
    return inventory, receipts


def resolve_selected_source(
    sample: dict[str, Any],
    inventory: dict[str, dict[str, Any]],
    receipts: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    objects: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        declared = sample[role]
        key = f"{RAW_PREFIX}/upstream/{sample['repo_id']}/{declared['path']}"
        row = inventory.get(key)
        receipt = receipts.get(key)
        if row is None or receipt is None:
            raise RuntimeError(f"selected source object is absent: {key}")
        expected = {
            "repo_id": sample["repo_id"],
            "revision": sample["revision"],
            "path": declared["path"],
            "size": declared["bytes"],
            "lfs_oid": declared["sha256"],
            "s3_key": key,
        }
        for field, value in expected.items():
            if row.get(field) != value:
                raise RuntimeError(f"selection/inventory drift for {role}.{field}")
        if (
            receipt.get("size") != declared["bytes"]
            or receipt.get("sha256") != declared["sha256"]
            or receipt.get("version_id") is None
            or receipt.get("server_side_encryption") != "AES256"
        ):
            raise RuntimeError(f"selection/receipt drift for {role}")
        objects[role] = {
            "bucket": RAW_BUCKET,
            "key": key,
            "uri": f"s3://{RAW_BUCKET}/{key}",
            "version_id": receipt["version_id"],
            "etag": receipt["etag"],
            "checksum_sha256": receipt["checksum_sha256"],
            "bytes": declared["bytes"],
            "sha256": declared["sha256"],
        }
    return {
        "sample_uri": f"s3://{RAW_BUCKET}/{RAW_PREFIX}/upstream/{sample['repo_id']}/",
        "objects": objects,
    }


def _head_identity(client: Any, source: dict[str, Any]) -> dict[str, Any]:
    head = client.head_object(
        Bucket=source["bucket"],
        Key=source["key"],
        ChecksumMode="ENABLED",
    )
    return {
        "version_id": head.get("VersionId"),
        "etag": head.get("ETag"),
        "checksum_sha256": head.get("ChecksumSHA256"),
        "bytes": head["ContentLength"],
        "sha256": head.get("Metadata", {}).get("sha256"),
        "server_side_encryption": head.get("ServerSideEncryption"),
    }


def assert_source_stable(client: Any, identity: dict[str, Any]) -> None:
    for role, source in identity["objects"].items():
        observed = _head_identity(client, source)
        expected = {
            "version_id": source["version_id"],
            "etag": source["etag"],
            "checksum_sha256": source["checksum_sha256"],
            "bytes": source["bytes"],
            "sha256": source["sha256"],
            "server_side_encryption": "AES256",
        }
        if observed != expected:
            raise RuntimeError(f"versioned Raw {role} identity changed")


def download_source_object(client: Any, source: dict[str, Any], destination: Path) -> None:
    client.download_file(
        source["bucket"],
        source["key"],
        str(destination),
        ExtraArgs={"ChecksumMode": "ENABLED"},
    )
    if destination.stat().st_size != source["bytes"]:
        raise RuntimeError(f"downloaded byte count differs: {source['key']}")
    if sha256_file(destination) != source["sha256"]:
        raise RuntimeError(f"downloaded SHA-256 differs: {source['key']}")


def selected_samples(manifest: dict[str, Any]) -> Iterable[dict[str, Any]]:
    return manifest["samples"]
