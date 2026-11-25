"""Task 396 local/formal candidate renderer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_metadata

from .config import *
from .render import (
    encode,
    multiview_frame,
    range_visualization,
    rasterize,
    read_ply_xyz,
)


def _raw_provenance(candidate: dict, root: Path) -> dict:
    value = candidate.get("raw_provenance")
    if value is None:
        path = root / "source-provenance.json"
        if not path.is_file():
            raise ValueError(f"missing exact Raw provenance: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "dataset_revision",
        "identity",
        "raw_audit",
        "object_count",
        "total_bytes",
        "objects",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invalid exact Raw provenance fields")
    if value["schema_version"] != "task396-sample-raw-provenance/1":
        raise ValueError("invalid exact Raw provenance schema")
    if value["dataset_revision"] != DATASET_REVISION:
        raise ValueError("Raw provenance dataset revision drift")
    if value["identity"] != candidate["identity"]:
        raise ValueError("Raw provenance source identity drift")
    audit = value["raw_audit"]
    if (
        not isinstance(audit, dict)
        or set(audit) != {"uri", "version_id", "sha256"}
        or f"?versionId={audit['version_id']}" not in audit["uri"]
        or len(audit["sha256"]) != 64
    ):
        raise ValueError("invalid Raw audit binding")
    objects = value["objects"]
    if (
        not isinstance(objects, list)
        or len(objects) != value["object_count"]
        or value["object_count"] <= 0
        or value["total_bytes"] != sum(item["bytes"] for item in objects)
    ):
        raise ValueError("invalid Raw object inventory totals")
    for item in objects:
        if set(item) != {"uri", "version_id", "bytes", "sha256", "member"}:
            raise ValueError("invalid Raw object identity")
        if (
            f"?versionId={item['version_id']}" not in item["uri"]
            or item["bytes"] <= 0
            or len(item["sha256"]) != 64
            or not item["member"]
        ):
            raise ValueError("invalid version-bound Raw object")
    return value


def _optional(candidate: dict, root: Path) -> dict:
    start = int(candidate["start_frame"])
    return {
        "dataset_revision": DATASET_REVISION,
        "source_identity": candidate["identity"],
        "window": {"start_frame": start, "end_frame": start + CLIP_FRAMES - 1},
        "raw_provenance": _raw_provenance(candidate, root),
    }


def generate(candidate: dict, output_root: Path, commit: str) -> Path:
    sample_id = candidate["sample_id"]
    destination = output_root / sample_id
    root = Path(candidate["source_root"])
    optional = _optional(candidate, root)
    if destination.exists():
        expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if {path.name for path in destination.iterdir() if path.is_file()} != expected_files or any((destination / name).stat().st_size == 0 for name in expected_files):
            raise ValueError(f"invalid existing four-file sample: {destination}")
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
        if metadata["optional"] != optional or metadata["source"]["split"] != candidate["split"]:
            raise ValueError("existing sample does not match the deterministic candidate")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError("existing Prompt drift")
        return destination
    temporary = output_root / f".{sample_id}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    start = int(candidate["start_frame"])
    rgb_frames, target_frames = [], []
    for frame_index in range(start, start + CLIP_FRAMES):
        paths = [root / f"image_{camera}" / f"{frame_index:06d}_{camera}.png" for camera in CAMERAS]
        rgb_frames.append(multiview_frame(paths))
        raster = rasterize(read_ply_xyz(root / "lidar" / f"{frame_index:06d}_lcam_front_lidar.ply"))
        target_frames.append(range_visualization(raster))
    encode(rgb_frames, temporary / "input_video.mp4", target=False)
    encode(target_frames, temporary / "target_video.mp4", target=True)
    (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
    metadata = {
        "schema_version": "1.2", "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": "TartanGround", "split": candidate["split"], "sample_id": f"{candidate['identity']}:{start}-{start + 39}", "uri": optional["raw_provenance"]["raw_audit"]["uri"]},
        "media": {
            "input": {"file": "input_video.mp4", "width": 640, "height": 640, "fps": FPS, "num_frames": CLIP_FRAMES},
            "target": {"file": "target_video.mp4", "width": 1024, "height": 384, "fps": FPS, "num_frames": CLIP_FRAMES},
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.rename(destination)
    return destination
