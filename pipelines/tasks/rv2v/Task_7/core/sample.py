"""Construct a five-part Task 7 RV2V sample without rewriting source media."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import compute_sample_fingerprint, validate_metadata
from src.config import (
    ACCEPTED_IDENTITY_SHA256,
    ADMISSION_POLICY_SHA256,
    DATASET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    REVISION,
    SOURCE_INVENTORY_SHA256,
    TASK_ID,
    TASK_NAME,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fps(rate: str) -> float:
    value = Fraction(rate)
    if value <= 0:
        raise ValueError("media average rate must be positive")
    return float(value)


def _media(role: str, selected: dict[str, Any]) -> dict[str, Any]:
    observed = selected[role]
    return {
        "file": f"{role}_video.mp4",
        "width": observed["width"],
        "height": observed["height"],
        "fps": _fps(observed["average_rate"]),
        "num_frames": observed["frame_count"],
    }


def build_sample_metadata(
    *, sample_root: Path, selected: dict[str, Any], pipeline_commit: str
) -> dict[str, Any]:
    """Verify the extracted source bytes and write Prompt plus Metadata 1.0."""
    if sample_root.name != selected["sample_id"]:
        raise ValueError("sample directory differs from the selected sample ID")
    paths = {
        "input": sample_root / "input_video.mp4",
        "target": sample_root / "target_video.mp4",
        "reference": sample_root / REFERENCE_PATH,
    }
    for role, path in paths.items():
        source = selected[role]
        if path.stat().st_size != source["bytes"]:
            raise RuntimeError(f"{role} byte count differs from the complete source audit")
        if sha256_file(path) != source["sha256"]:
            raise RuntimeError(f"{role} SHA-256 differs from the complete source audit")

    instruction = selected["instruction"]
    (sample_root / "prompt.txt").write_text(instruction + "\n", encoding="utf-8")
    reference_asset = {
        "path": REFERENCE_PATH,
        "mime_type": "image/jpeg",
        "bytes": paths["reference"].stat().st_size,
        "sha256": selected["reference"]["sha256"],
        "properties": {
            "width": selected["reference"]["width"],
            "height": selected["reference"]["height"],
        },
    }
    archive = selected["archive"]
    source_uri = (
        f"s3://{archive['bucket']}/{archive['key']}"
        f"?versionId={archive['version_id']}#{selected['source_sample_id']}"
    )
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": selected["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": f"{DATASET}@{REVISION}",
            "split": selected["split"],
            "sample_id": selected["source_sample_id"],
            "uri": source_uri,
        },
        "media": {
            "input": _media("input", selected),
            "target": _media("target", selected),
        },
        "reference": {"directory": "reference", "assets": [reference_asset]},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "task_semantics": "reference_guided_global_style_transfer",
            "reference_semantics": {
                REFERENCE_PATH: {
                    "role": "desired_global_style_reference",
                    "source": "publisher_native_img_ref",
                    "target_derived": False,
                }
            },
            "evaluation": {
                "style_fidelity": "match the Reference's global visual style",
                "content_motion_preservation": "preserve Input content, geometry, and motion",
                "temporal_consistency": "avoid framewise style flicker",
            },
            "source_archive": archive,
            "source_members": selected["members"],
            "source_identity": {
                "inventory_sha256": SOURCE_INVENTORY_SHA256,
                "accepted_identity_sha256": ACCEPTED_IDENTITY_SHA256,
                "admission_policy_sha256": ADMISSION_POLICY_SHA256,
                "canonical_ordinal": selected["canonical_ordinal"],
                "leakage_component_id": selected["leakage_component_id"],
            },
            "selection": {
                "strata": selected["strata"],
                "reason": selected["selection_reason"],
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=selected["sample_id"],
        expected_commit=pipeline_commit,
    )
    (sample_root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
