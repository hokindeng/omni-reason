"""Validation helpers for the unified cross-profile candidate stream."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config as defaults
from .registry import RegistryBundle


SCHEMA_VERSION = "tv2v-global-candidate-manifest/0.1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_profile_ids(registries: RegistryBundle) -> list[str]:
    return sorted(
        registries.profiles_by_id,
        key=lambda profile_id: int(profile_id.split("-")[1]),
    )


def validate_candidate_manifest(
    manifest_path: Path,
    registries: RegistryBundle,
    profile_registry_path: Path,
    source_registry_path: Path,
) -> dict:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("candidate manifest schema_version mismatch")
    if manifest.get("status") != "COMPLETE":
        raise ValueError("candidate manifest is not COMPLETE")
    if manifest.get("pipeline_version") != defaults.PIPELINE_VERSION:
        raise ValueError("candidate manifest pipeline_version mismatch")
    if manifest.get("source_read_mode") != "canonical_raw":
        raise ValueError(
            "candidate manifest must be enumerated from canonical Raw"
        )
    expected_raw_manifest = registries.source_registry["raw_copy_dry_run"][
        "manifest_uncompressed_sha256"
    ]
    if manifest.get("raw_manifest_sha256") != expected_raw_manifest:
        raise ValueError("candidate manifest Raw object manifest hash mismatch")
    if manifest.get("profile_registry_sha256") != file_sha256(
        profile_registry_path
    ):
        raise ValueError("candidate manifest profile registry hash mismatch")
    if manifest.get("source_registry_sha256") != file_sha256(
        source_registry_path
    ):
        raise ValueError("candidate manifest source registry hash mismatch")
    expected_profile_ids = ordered_profile_ids(registries)
    ranges = manifest.get("profile_ranges")
    if not isinstance(ranges, list):
        raise ValueError("candidate manifest profile_ranges must be a list")
    if [item.get("profile_id") for item in ranges] != expected_profile_ids:
        raise ValueError("candidate manifest profile order mismatch")
    next_index = 0
    for item in ranges:
        count = item.get("candidate_count")
        start = item.get("start_index")
        end = item.get("end_index_exclusive")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            or start != next_index
            or end != start + count
        ):
            raise ValueError(
                f"candidate manifest has an invalid range for "
                f"{item.get('profile_id')}"
            )
        next_index = end
    if manifest.get("profile_count") != len(expected_profile_ids):
        raise ValueError("candidate manifest profile_count mismatch")
    if manifest.get("total_candidate_count") != next_index:
        raise ValueError("candidate manifest total_candidate_count mismatch")
    return manifest
