"""Candidate construction and sample generation for Task 435."""

from __future__ import annotations

import json
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    CAMERAS,
    CLIP_FRAMES,
    DATASET,
    DATASET_REVISION,
    FPS,
    PANEL_SIZE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    SOURCE_VIEW_SIZE,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
    prompt_for,
)
from .render import composite_frame, encode, read_view
from .validation import validate_sample


def build_candidates(records: list[dict]) -> list[dict]:
    """Expand trajectory windows into four hidden-camera candidates."""
    candidates = []
    for record in records:
        for camera in CAMERAS:
            item = dict(record)
            item["hidden_camera"] = camera
            candidates.append(item)
    candidates.sort(
        key=lambda item: (
            SPLIT_ORDER[item["split"]], item["identity"], int(item["start_frame"]),
            CAMERAS.index(item["hidden_camera"]),
        )
    )
    for ordinal, item in enumerate(candidates, start=1):
        item["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
    return candidates


def _raw_provenance(candidate: dict) -> dict:
    value = candidate["raw_provenance"]
    required = {"audit_uri", "audit_sha256", "rgb_archives"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("raw_provenance must bind audit_uri, audit_sha256, and rgb_archives")
    if "?versionId=" not in value["audit_uri"] or len(value["audit_sha256"]) != 64:
        raise ValueError("Raw audit must use an exact VersionId and SHA-256")
    archives = value["rgb_archives"]
    if not isinstance(archives, list) or len(archives) != 4:
        raise ValueError("exactly four RGB archives are required")
    if {item.get("camera") for item in archives} != set(CAMERAS):
        raise ValueError("Raw archive camera set mismatch")
    for item in archives:
        if set(item) != {"camera", "uri", "version_id", "bytes", "sha256"}:
            raise ValueError("invalid Raw RGB archive fields")
        if (
            f"?versionId={item['version_id']}" not in item["uri"]
            or int(item["bytes"]) <= 0
            or len(item["sha256"]) != 64
        ):
            raise ValueError("invalid version-bound Raw RGB archive")
    return value


def _optional(candidate: dict) -> dict:
    start = int(candidate["start_frame"])
    return {
        "dataset_revision": DATASET_REVISION,
        "source_identity": candidate["identity"],
        "window": {"start_frame": start, "end_frame": start + CLIP_FRAMES - 1},
        "hidden_camera": candidate["hidden_camera"],
        "visible_cameras": [camera for camera in CAMERAS if camera != candidate["hidden_camera"]],
        "raw_provenance": _raw_provenance(candidate),
    }


def _source_frame(root: Path, camera: str, frame_index: int) -> Path:
    return root / f"image_{camera}" / f"{frame_index:06d}_{camera}.png"


def generate(candidate: dict, output_root: Path, commit: str) -> tuple[Path, str]:
    sample_id = candidate["sample_id"]
    destination = output_root / sample_id
    prompt = prompt_for(candidate["hidden_camera"])
    optional = _optional(candidate)
    if destination.exists():
        metadata = validate_sample(destination, expected_commit=commit)
        if metadata["optional"] != optional or (destination / "prompt.txt").read_text(encoding="utf-8") != prompt + "\n":
            raise ValueError("existing sample does not match deterministic candidate")
        return destination, "verified-existing"

    temporary = output_root / f".{sample_id}.tmp"
    if temporary.exists():
        raise ValueError(f"stale temporary directory requires archival: {temporary}")
    temporary.mkdir(parents=True)
    root = Path(candidate["source_root"])
    hidden = candidate["hidden_camera"]
    start = int(candidate["start_frame"])
    input_frames, target_frames = [], []
    for index in range(start, start + CLIP_FRAMES):
        paths = {camera: _source_frame(root, camera, index) for camera in CAMERAS}
        input_frames.append(composite_frame(paths, hidden))
        target_frames.append(read_view(paths[hidden]))
    encode(input_frames, temporary / "input_video.mp4")
    encode(target_frames, temporary / "target_video.mp4")
    (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8", newline="\n")
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": candidate["split"],
            "sample_id": f"{candidate['identity']}:{start}-{start + CLIP_FRAMES - 1}:{hidden}",
            "uri": optional["raw_provenance"]["audit_uri"],
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": PANEL_SIZE * 2, "height": PANEL_SIZE * 2, "fps": FPS, "num_frames": CLIP_FRAMES},
            "target": {"file": "target_video.mp4", "width": SOURCE_VIEW_SIZE, "height": SOURCE_VIEW_SIZE, "fps": FPS, "num_frames": CLIP_FRAMES},
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit)
    (temporary / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validate_sample(temporary, expected_commit=commit, expected_sample_id=sample_id)
    temporary.rename(destination)
    return destination, "created"
