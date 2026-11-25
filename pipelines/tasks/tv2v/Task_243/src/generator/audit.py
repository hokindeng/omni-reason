"""Independent render-audit construction and validation for Task 243."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .render import FPS, HEIGHT, WIDTH
from .geometry import Scene


SHA256 = re.compile(r"^[0-9a-f]{64}$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_sha256(path: np.ndarray) -> str:
    stable = [[round(float(value), 6) for value in point] for point in path]
    encoded = json.dumps(stable, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_render_audit(
    *, sample_id: str, scene: Scene, path: np.ndarray,
    observed_pixels: list[int], input_video: Path, target_video: Path,
) -> dict[str, Any]:
    if len(path) != len(observed_pixels):
        raise ValueError("path and observation audit lengths differ")
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    growth = np.diff(np.asarray(observed_pixels, dtype=np.int64))
    audit = {
        "schema": "task243-render-audit/1",
        "sample_id": sample_id,
        "candidate_id": scene.scene_name,
        "candidate_config_sha256": scene.source_digest,
        "renderer": {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frame_count": len(path),
        },
        "path": {
            "sha256": path_sha256(path),
            "start_xy_mm": [round(float(value), 6) for value in path[0]],
            "end_xy_mm": [round(float(value), 6) for value in path[-1]],
            "total_distance_mm": round(float(steps.sum()), 6),
            "maximum_frame_step_mm": round(float(steps.max(initial=0.0)), 6),
        },
        "observation": {
            "observed_pixels_per_frame": observed_pixels,
            "initial_observed_pixels": observed_pixels[0],
            "final_observed_pixels": observed_pixels[-1],
            "growth_frame_count": int(np.count_nonzero(growth > 0)),
            "monotonic": bool(np.all(growth >= 0)),
        },
        "media": {
            "input_video_sha256": file_sha256(input_video),
            "target_video_sha256": file_sha256(target_video),
        },
    }
    validate_render_audit(audit, sample_id=sample_id, source_digest=scene.source_digest)
    return audit


def validate_render_audit(
    audit: dict[str, Any], *, sample_id: str, source_digest: str,
    input_video: Path | None = None, target_video: Path | None = None,
) -> dict[str, Any]:
    expected_fields = [
        "schema", "sample_id", "candidate_id", "candidate_config_sha256",
        "renderer", "path", "observation", "media",
    ]
    if list(audit) != expected_fields:
        raise ValueError("render audit fields are not canonical")
    if audit["schema"] != "task243-render-audit/1" or audit["sample_id"] != sample_id:
        raise ValueError("render audit identity mismatch")
    if audit["candidate_config_sha256"] != source_digest:
        raise ValueError("render audit candidate digest mismatch")
    if not re.fullmatch(r"candidate-\d{9}", str(audit["candidate_id"])):
        raise ValueError("render audit candidate ID is invalid")
    renderer = audit["renderer"]
    if renderer.get("width") != WIDTH or renderer.get("height") != HEIGHT or renderer.get("fps") != FPS:
        raise ValueError("render audit media constants mismatch")
    frame_count = renderer.get("frame_count")
    if not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("render audit frame count is invalid")
    path_record = audit["path"]
    if not isinstance(path_record.get("sha256"), str) or not SHA256.fullmatch(path_record["sha256"]):
        raise ValueError("render audit path digest is invalid")
    for key in ("total_distance_mm", "maximum_frame_step_mm"):
        value = path_record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"render audit {key} is invalid")
    if float(path_record["maximum_frame_step_mm"]) > 350.0:
        raise ValueError("camera moves more than 350 mm in one output frame")
    counts = audit["observation"].get("observed_pixels_per_frame")
    if not isinstance(counts, list) or len(counts) != frame_count or not all(isinstance(value, int) and value > 0 for value in counts):
        raise ValueError("render audit observation series is invalid")
    differences = np.diff(np.asarray(counts, dtype=np.int64))
    observation = audit["observation"]
    if not bool(observation.get("monotonic")) or np.any(differences < 0):
        raise ValueError("observed floor-plan area must be monotonic")
    if observation.get("initial_observed_pixels") != counts[0] or observation.get("final_observed_pixels") != counts[-1]:
        raise ValueError("render audit observation endpoints mismatch")
    if observation.get("growth_frame_count") != int(np.count_nonzero(differences > 0)):
        raise ValueError("render audit growth-frame count mismatch")
    if counts[-1] <= counts[0] or observation["growth_frame_count"] < 2:
        raise ValueError("walkthrough does not reveal enough new map area")
    media = audit["media"]
    for key in ("input_video_sha256", "target_video_sha256"):
        if not isinstance(media.get(key), str) or not SHA256.fullmatch(media[key]):
            raise ValueError(f"render audit {key} is invalid")
    if media["input_video_sha256"] == media["target_video_sha256"]:
        raise ValueError("input and target videos must not be byte-identical")
    if input_video is not None and file_sha256(input_video) != media["input_video_sha256"]:
        raise ValueError("input video digest differs from render audit")
    if target_video is not None and file_sha256(target_video) != media["target_video_sha256"]:
        raise ValueError("target video digest differs from render audit")
    return {
        "sample_id": sample_id,
        "frame_count": frame_count,
        "final_observed_pixels": counts[-1],
        "valid": True,
    }


def read_render_audit(
    path: Path, *, sample_id: str, source_digest: str,
    input_video: Path | None = None, target_video: Path | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"render audit is missing: {path}")
    return validate_render_audit(
        json.loads(path.read_text(encoding="utf-8")), sample_id=sample_id,
        source_digest=source_digest, input_video=input_video, target_video=target_video,
    )
