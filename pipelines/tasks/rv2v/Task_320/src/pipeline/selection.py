"""Exact sealed-Raw population binding for Task_320 Gate B."""

from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath
from typing import Any, Mapping

from .config import (
    EXPECTED_FULL_SAMPLES,
    FINAL_POOL_KEY_PREFIXES,
    POPULATION_SHA256,
    POPULATION_VERSION_ID,
    SELECTED_LONG_SAMPLES,
    SELECTED_SHORT_SAMPLES,
    SOURCE_REVISION,
    TASK_ID,
    canonical_sample_id,
)
from .raw_contract import canonical_source_order, validate_quality_record
from .reference_contract import resolve_embodiment

POPULATION_SCHEMA = "task320-v32-reference-complete-final-raw-population/1"
INVENTORY_SCHEMA = "task320-selected-raw-inventory/1"
EXPECTED_UPLOADS = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
VERIFIED_UPLOAD_STATUSES = frozenset(
    {
        "uploaded-verified",
        "already-present-verified",
    }
)


class SelectionContractError(ValueError):
    """The selected Raw population differs from its immutable seal."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require_int(value: Any, expected: int, field: str) -> None:
    if isinstance(value, bool) or value != expected:
        raise SelectionContractError(f"{field} must equal {expected}")


def validate_population_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise SelectionContractError("population manifest must be an object")
    if manifest.get("schema_version") != POPULATION_SCHEMA:
        raise SelectionContractError("population manifest schema differs")
    if manifest.get("task") != TASK_ID:
        raise SelectionContractError("population task differs")
    if manifest.get("source_revision") != SOURCE_REVISION:
        raise SelectionContractError("population source revision differs")
    if manifest.get("quality_contract") != "strict-local-quality-segmentation-v3.1":
        raise SelectionContractError("population quality contract differs")
    if manifest.get("status") != "REFERENCE_COMPLETE":
        raise SelectionContractError("population Reference status differs")
    reference_ids = manifest.get("reference_complete_embodiment_ids")
    if (
        not isinstance(reference_ids, list)
        or len(reference_ids) != 19
        or reference_ids != sorted(reference_ids)
        or len(reference_ids) != len(set(reference_ids))
        or any("rh5dg2" in str(item).lower() for item in reference_ids)
    ):
        raise SelectionContractError("population Reference-complete roster differs")
    _require_int(
        manifest.get("selected_sample_count"),
        EXPECTED_FULL_SAMPLES,
        "selected_sample_count",
    )
    _require_int(
        manifest.get("selected_long_count"),
        SELECTED_LONG_SAMPLES,
        "selected_long_count",
    )
    _require_int(
        manifest.get("selected_short_count"),
        SELECTED_SHORT_SAMPLES,
        "selected_short_count",
    )
    _require_int(
        manifest.get("payload_object_count"),
        EXPECTED_FULL_SAMPLES * 4,
        "payload_object_count",
    )
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_FULL_SAMPLES:
        raise SelectionContractError("population samples do not contain exactly 10,000 rows")
    observed_ids: set[str] = set()
    observed_long = 0
    observed_short = 0
    for row in samples:
        if not isinstance(row, dict):
            raise SelectionContractError("population sample row must be an object")
        raw_sample_id = row.get("sample_id")
        if not isinstance(raw_sample_id, str) or not raw_sample_id:
            raise SelectionContractError("population sample_id is missing")
        if raw_sample_id in observed_ids:
            raise SelectionContractError(f"duplicate population sample: {raw_sample_id}")
        observed_ids.add(raw_sample_id)
        short = row.get("shorter_than_one_second")
        if not isinstance(short, bool):
            raise SelectionContractError("shorter_than_one_second must be boolean")
        observed_short += int(short)
        observed_long += int(not short)
        pool_prefix = row.get("pool_prefix")
        if (
            not isinstance(pool_prefix, str)
            or not pool_prefix.endswith(raw_sample_id)
            or not pool_prefix.startswith(FINAL_POOL_KEY_PREFIXES)
        ):
            raise SelectionContractError(f"pool_prefix differs: {raw_sample_id}")
        embodiment_id = row.get("embodiment_id")
        if (
            embodiment_id not in reference_ids
            or "rh5dg2" in str(embodiment_id).lower()
        ):
            raise SelectionContractError(
                f"sample Reference embodiment differs: {raw_sample_id}"
            )
        uploads = row.get("uploads")
        if not isinstance(uploads, list) or len(uploads) != 4:
            raise SelectionContractError(f"selected sample must have four uploads: {raw_sample_id}")
        by_name: dict[str, dict[str, Any]] = {}
        for upload in uploads:
            if not isinstance(upload, dict):
                raise SelectionContractError("upload identity must be an object")
            key = upload.get("key")
            name = PurePosixPath(str(key)).name
            if name in by_name:
                raise SelectionContractError(f"duplicate selected upload: {raw_sample_id}/{name}")
            if str(PurePosixPath(str(key)).parent) != pool_prefix:
                raise SelectionContractError(f"selected upload escaped pool_prefix: {key}")
            if upload.get("status") not in VERIFIED_UPLOAD_STATUSES:
                raise SelectionContractError(f"selected upload is not verified: {key}")
            if not isinstance(upload.get("version_id"), str) or not upload["version_id"]:
                raise SelectionContractError(f"selected upload has no VersionId: {key}")
            if not isinstance(upload.get("bytes"), int) or upload["bytes"] < 1:
                raise SelectionContractError(f"selected upload bytes are invalid: {key}")
            digest = upload.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise SelectionContractError(f"selected upload SHA-256 is invalid: {key}")
            by_name[name] = upload
        if set(by_name) != EXPECTED_UPLOADS:
            raise SelectionContractError(f"selected upload names differ: {raw_sample_id}")
    if observed_long != SELECTED_LONG_SAMPLES or observed_short != SELECTED_SHORT_SAMPLES:
        raise SelectionContractError("selected duration counts differ")
    return manifest


def _validate_manifest_metadata_pair(
    row: dict[str, Any], metadata: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    quality = validate_quality_record(metadata)
    for field in (
        "sample_id",
        "replacement_scope",
        "source_dataset",
        "source_path",
        "target_name",
    ):
        if quality[field] != row.get(field):
            raise SelectionContractError(
                f"Raw metadata.{field} differs for {row.get('sample_id')}"
            )
    timeline = quality["timeline"]
    for field in (
        "fps",
        "frame_count",
        "first_position",
        "last_position",
        "first_source_tick",
        "last_source_tick",
        "shorter_than_one_second",
    ):
        if timeline[field] != row.get(field):
            raise SelectionContractError(
                f"Raw metadata.timeline.{field} differs for {row.get('sample_id')}"
            )
    if abs(float(timeline["duration_seconds"]) - float(row.get("duration_seconds"))) > 1e-9:
        raise SelectionContractError(
            f"Raw metadata duration differs for {row.get('sample_id')}"
        )
    embodiment = resolve_embodiment(
        quality["replacement_scope"],
        quality["target_name"],
        source_path=quality["source_path"],
    )
    return quality, embodiment


def build_selected_inventory(
    manifest: Any,
    metadata_by_raw_sample_id: Mapping[str, Any],
) -> dict[str, Any]:
    population = validate_population_manifest(manifest)
    expected_ids = {row["sample_id"] for row in population["samples"]}
    if set(metadata_by_raw_sample_id) != expected_ids:
        missing = sorted(expected_ids - set(metadata_by_raw_sample_id))[:5]
        extra = sorted(set(metadata_by_raw_sample_id) - expected_ids)[:5]
        raise SelectionContractError(
            f"metadata set differs from selected population: missing={missing}, extra={extra}"
        )
    candidates: list[dict[str, Any]] = []
    for row in population["samples"]:
        quality, embodiment = _validate_manifest_metadata_pair(
            row,
            metadata_by_raw_sample_id[row["sample_id"]],
        )
        uploads = {
            PurePosixPath(item["key"]).name: item for item in row["uploads"]
        }
        candidates.append(
            {
                "raw_sample_id": row["sample_id"],
                "replacement_scope": quality["replacement_scope"],
                "embodiment_id": embodiment["id"],
                "canonical_render_path": embodiment["canonical_render_path"],
                "source_dataset": quality["source_dataset"],
                "source_split": PurePosixPath(quality["source_path"]).parts[0],
                "source_path": quality["source_path"],
                "source_order": list(canonical_source_order(quality, embodiment["id"])),
                "duration_seconds": quality["timeline"]["duration_seconds"],
                "shorter_than_one_second": quality["timeline"]["shorter_than_one_second"],
                "raw_objects": uploads,
            }
        )
    candidates.sort(key=lambda item: tuple(item["source_order"]))
    for ordinal, candidate in enumerate(candidates):
        candidate["ordinal"] = ordinal
        candidate["sample_id"] = canonical_sample_id(ordinal)
    inventory = {
        "schema_version": INVENTORY_SCHEMA,
        "task": TASK_ID,
        "source_revision": SOURCE_REVISION,
        "population_manifest": {
            "version_id": POPULATION_VERSION_ID,
            "sha256": POPULATION_SHA256,
        },
        "sample_count": len(candidates),
        "raw_object_count": len(candidates) * 4,
        "samples": candidates,
    }
    inventory["inventory_sha256"] = sha256_bytes(canonical_json(inventory))
    return inventory
