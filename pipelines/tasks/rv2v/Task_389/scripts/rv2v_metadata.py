"""Task_389 RV2V metadata allowlist and contract validation.

The Full producer consumes historical TV2V metadata as private generation
input, but emits only the fields approved by the merged RV2V Gate-B contract.
No source annotation answer is copied by default.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[2]))
from reference.metadata_contract.core.base import (  # noqa: E402
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

TOP_LEVEL_KEYS = (
    "schema_version", "sample_id", "task", "source", "media", "reference",
    "pipeline", "optional", "identity",
)
TASK_KEYS = ("id", "name", "modality")
SOURCE_KEYS = ("dataset", "split", "sample_id", "uri")
MEDIA_KEYS = ("input", "target")
MEDIA_ITEM_KEYS = ("file", "width", "height", "fps", "num_frames")
REFERENCE_KEYS = ("directory", "assets")
REFERENCE_ASSET_KEYS = ("path", "mime_type", "bytes", "sha256", "properties")
PIPELINE_KEYS = ("name", "version", "commit")
IDENTITY_KEYS = ("sample_fingerprint",)
OPTIONAL_KEYS = (
    "canonical_sample_index",
    "candidate_id",
    "window",
    "official_keyframe_count",
    "composition_event_count",
    "action_type_combinations",
    "selection_tier",
    "focal_person_count",
    "focal_policy",
    "display_label_policy",
    "bbox_display_policy",
    "dashboard_policy",
    "source_canvas",
    "frame_annotations",
    "identity_reference_frame_index",
)
WINDOW_KEYS = ("annotation_start_seconds", "frames", "fps", "stride_frames")
SOURCE_CANVAS_KEYS = ("width", "height", "right_dashboard_width")
FRAME_ANNOTATION_KEYS = (
    "frame_index", "official_keyframe_timestamp", "dashboard_snapshot_timestamp",
)

# Defense in depth: these are known historical target-answer fields. The
# allowlist below rejects these and every future unknown field as well.
KNOWN_TARGET_ONLY_KEYS = frozenset({
    "official_action_snapshots", "focal_boxes", "bbox_normalized",
    "official_actions", "display_actions", "annotation_sha256", "entity_id",
    "person_id", "track_id",
})


def _select(value: dict[str, Any], keys: tuple[str, ...], field: str) -> dict[str, Any]:
    missing = [key for key in keys if key not in value]
    if missing:
        raise ValueError(f"{field} missing approved keys: {missing}")
    return {key: json.loads(json.dumps(value[key])) for key in keys}


def build_metadata(
    source_metadata: dict[str, Any],
    *,
    producing_commit: str,
    pipeline_name: str,
    pipeline_version: str,
    reference_assets: list[dict[str, Any]],
    identity_reference_frame_index: int,
) -> dict[str, Any]:
    """Construct canonical RV2V metadata from the Gate-B allowlist."""
    task = _select(source_metadata["task"], ("id", "name"), "task")
    task["modality"] = "rv2v"
    source = _select(source_metadata["source"], SOURCE_KEYS, "source")
    media_source = source_metadata["media"]
    media = {
        role: _select(media_source[role], MEDIA_ITEM_KEYS, f"media.{role}")
        for role in MEDIA_KEYS
    }
    source_optional = source_metadata["optional"]
    optional: dict[str, Any] = {}
    for key in OPTIONAL_KEYS:
        if key == "identity_reference_frame_index":
            optional[key] = int(identity_reference_frame_index)
        elif key == "window":
            optional[key] = _select(source_optional[key], WINDOW_KEYS, "optional.window")
        elif key == "source_canvas":
            optional[key] = _select(
                source_optional[key], SOURCE_CANVAS_KEYS, "optional.source_canvas"
            )
        elif key == "frame_annotations":
            optional[key] = [
                {
                    "frame_index": int(annotation["frame_index"]),
                    "official_keyframe_timestamp": annotation.get(
                        "official_keyframe_timestamp"
                    ),
                    "dashboard_snapshot_timestamp": annotation.get(
                        "dashboard_snapshot_timestamp"
                    ),
                }
                for annotation in source_optional[key]
            ]
        else:
            optional[key] = json.loads(json.dumps(source_optional[key]))
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": source_metadata["sample_id"],
        "task": task,
        "source": source,
        "media": media,
        "reference": {
            "directory": "reference",
            "assets": sorted(reference_assets, key=lambda asset: asset["path"]),
        },
        "pipeline": {
            "name": pipeline_name,
            "version": pipeline_version,
            "commit": producing_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_task389_metadata(metadata, expected_commit=producing_commit)
    return metadata


def _assert_exact_keys(value: Any, keys: tuple[str, ...], field: str) -> None:
    if not isinstance(value, dict) or tuple(value) != keys:
        raise ValueError(f"{field} keys differ from approved allowlist")


def _walk_keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _walk_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def find_target_only_keys(metadata: dict[str, Any]) -> list[str]:
    return sorted(set(_walk_keys(metadata)) & KNOWN_TARGET_ONLY_KEYS)


def validate_task389_metadata(
    metadata: dict[str, Any], *, expected_commit: str
) -> None:
    """Validate shared RV2V Metadata 1.0 plus Task_389's approved allowlist."""
    validate_metadata(metadata, expected_commit=expected_commit)
    _assert_exact_keys(metadata, TOP_LEVEL_KEYS, "metadata")
    _assert_exact_keys(metadata["task"], TASK_KEYS, "metadata.task")
    _assert_exact_keys(metadata["source"], SOURCE_KEYS, "metadata.source")
    _assert_exact_keys(metadata["media"], MEDIA_KEYS, "metadata.media")
    for role in MEDIA_KEYS:
        _assert_exact_keys(
            metadata["media"][role], MEDIA_ITEM_KEYS, f"metadata.media.{role}"
        )
    _assert_exact_keys(metadata["reference"], REFERENCE_KEYS, "metadata.reference")
    for index, asset in enumerate(metadata["reference"]["assets"]):
        _assert_exact_keys(
            asset, REFERENCE_ASSET_KEYS, f"metadata.reference.assets[{index}]"
        )
    _assert_exact_keys(metadata["pipeline"], PIPELINE_KEYS, "metadata.pipeline")
    _assert_exact_keys(metadata["optional"], OPTIONAL_KEYS, "metadata.optional")
    _assert_exact_keys(metadata["optional"]["window"], WINDOW_KEYS, "metadata.optional.window")
    _assert_exact_keys(
        metadata["optional"]["source_canvas"],
        SOURCE_CANVAS_KEYS,
        "metadata.optional.source_canvas",
    )
    for index, annotation in enumerate(metadata["optional"]["frame_annotations"]):
        _assert_exact_keys(
            annotation,
            FRAME_ANNOTATION_KEYS,
            f"metadata.optional.frame_annotations[{index}]",
        )
    _assert_exact_keys(metadata["identity"], IDENTITY_KEYS, "metadata.identity")
    leaked = find_target_only_keys(metadata)
    if leaked:
        raise ValueError(f"metadata contains target-only keys: {leaked}")


def validate_task389_sample(sample_directory: Path, *, expected_commit: str) -> None:
    validate_sample_directory(sample_directory, expected_commit=expected_commit)
    metadata = json.loads((sample_directory / "metadata.json").read_text(encoding="utf-8"))
    validate_task389_metadata(metadata, expected_commit=expected_commit)
