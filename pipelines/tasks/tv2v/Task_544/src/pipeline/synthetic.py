"""Deterministic full-frame overscan augmentation for Task 544.

This module creates an internal training augmentation from a stable RGB clip.  It
is deliberately separate from the canonical four-file V2V sample: the exact
boundary masks and camera path are retained as auxiliary provenance so that
generated pixels are never mistaken for recorded target pixels.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_URI = re.compile(r"^(?:s3://[^/].+|generator://[^/].+)$")
_CANDIDATE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class OverscanResult:
    """Synthetic pair plus exact boundary provenance arrays."""

    input_frames: np.ndarray
    target_frames: np.ndarray
    valid_mask: np.ndarray
    border_mask: np.ndarray
    temporal_reused_mask: np.ndarray
    generated_mask: np.ndarray
    metadata: dict[str, Any]


def _stable_seed(parent_source_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{parent_source_id}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _smooth_noise(rng: np.random.Generator, count: int) -> np.ndarray:
    if count == 1:
        return np.zeros(1, dtype=np.float64)
    raw = rng.normal(0.0, 1.0, count)
    kernel = np.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    padded = np.pad(raw, (2, 2), mode="edge")
    smoothed = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    scale = float(np.max(np.abs(smoothed)))
    return smoothed / scale if scale else smoothed


def camera_path(
    frame_count: int,
    width: int,
    height: int,
    *,
    parent_source_id: str,
    seed: int,
) -> list[dict[str, float | int | str]]:
    """Create a bounded intentional-motion plus high-frequency shake path."""
    if frame_count < 1 or width < 2 or height < 2:
        raise ValueError("camera path requires positive frame and image geometry")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(_stable_seed(parent_source_id, seed))
    time = np.linspace(0.0, 1.0, frame_count)
    low_x = np.linspace(rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), frame_count)
    low_y = np.linspace(rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), frame_count)
    low_angle = np.linspace(
        rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), frame_count
    )
    shake_x = _smooth_noise(rng, frame_count)
    shake_y = _smooth_noise(rng, frame_count)
    shake_angle = _smooth_noise(rng, frame_count)
    # Keep the path small enough to exercise boundary completion without making
    # the synthetic pair a novel-view task.
    tx = width * (0.20 * low_x + 0.055 * shake_x)
    ty = height * (0.20 * low_y + 0.055 * shake_y)
    angle = 0.55 * low_angle + 0.16 * shake_angle
    scale = 1.0 + 0.006 * np.sin(2.0 * np.pi * time + rng.uniform(0.0, 2.0 * np.pi))
    result = []
    for index in range(frame_count):
        if index == 0:
            dx, dy = float(tx[index]), float(ty[index])
        else:
            dx = float(tx[index] - tx[index - 1])
            dy = float(ty[index] - ty[index - 1])
        if abs(dx) + abs(dy) < 0.05:
            direction = "stationary"
        elif abs(dx) >= abs(dy):
            direction = "right" if dx > 0 else "left"
        else:
            direction = "down" if dy > 0 else "up"
        result.append(
            {
                "frame_index": index,
                "translation_x_px": round(float(tx[index]), 6),
                "translation_y_px": round(float(ty[index]), 6),
                "rotation_deg": round(float(angle[index]), 6),
                "scale": round(float(scale[index]), 8),
                "flow_direction": direction,
                "flow_direction_xy": [round(dx, 6), round(dy, 6)],
            }
        )
    return result


def _warp(frame: np.ndarray, pose: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    height, width = frame.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(
        center,
        float(pose["rotation_deg"]),
        float(pose["scale"]),
    )
    matrix[0, 2] += float(pose["translation_x_px"])
    matrix[1, 2] += float(pose["translation_y_px"])
    warped = cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    source_mask = np.full((height, width), 255, dtype=np.uint8)
    valid = cv2.warpAffine(
        source_mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, valid > 0


def _validate_frames(frames: np.ndarray) -> np.ndarray:
    value = np.asarray(frames)
    if value.ndim != 4 or value.shape[-1] != 3:
        raise ValueError("stable_frames must have shape [T, H, W, 3]")
    if value.shape[0] < 2 or value.shape[1] < 2 or value.shape[2] < 2:
        raise ValueError("stable_frames must contain at least two frames and pixels")
    if value.dtype != np.uint8:
        raise ValueError("stable_frames must use uint8 RGB/BGR pixels")
    return np.ascontiguousarray(value)


def generate_overscan(
    stable_frames: np.ndarray,
    *,
    candidate_id: str,
    parent_source_id: str,
    seed: int,
    source_uri: str | None = None,
    temporal_radius: int = 2,
) -> OverscanResult:
    """Generate a deterministic no-crop synthetic input from stable frames.

    ``valid_mask`` describes pixels directly observed after the current camera
    transform.  Pixels outside it are first copied from a nearby transformed
    frame (``temporal_reused_mask``).  Any remainder is filled with OpenCV
    inpainting and marked ``generated_mask``.  The target is always the exact
    input stable frame sequence.
    """
    frames = _validate_frames(stable_frames)
    if not _CANDIDATE_ID.fullmatch(candidate_id):
        raise ValueError("candidate_id must be a simple path-safe identifier")
    if not parent_source_id:
        raise ValueError("parent_source_id must not be empty")
    if source_uri is None:
        source_uri = f"generator://Task_544/{candidate_id}"
    if not _URI.fullmatch(source_uri):
        raise ValueError("source_uri must use s3:// or generator://")
    if not isinstance(temporal_radius, int) or temporal_radius < 1:
        raise ValueError("temporal_radius must be a positive integer")

    frame_count, height, width, _ = frames.shape
    path = camera_path(
        frame_count,
        width,
        height,
        parent_source_id=parent_source_id,
        seed=seed,
    )
    warped = []
    valid = []
    for frame, pose in zip(frames, path):
        current, current_valid = _warp(frame, pose)
        warped.append(current)
        valid.append(current_valid)
    warped_array = np.stack(warped)
    valid_array = np.stack(valid)
    input_array = warped_array.copy()
    # Use an explicit materialized boolean array.  This avoids relying on the
    # ndarray unary-invert fast path, which has produced aliasing on some
    # Python/NumPy combinations for long frame stacks.
    border_array = np.logical_not(valid_array).copy()
    reused_array = np.zeros_like(valid_array)
    generated_array = np.zeros_like(valid_array)

    for index in range(frame_count):
        missing = border_array[index].copy()
        for distance in range(1, temporal_radius + 1):
            for neighbor in (index - distance, index + distance):
                if not 0 <= neighbor < frame_count or not np.any(missing):
                    continue
                take = missing & valid_array[neighbor]
                input_array[index][take] = warped_array[neighbor][take]
                reused_array[index] |= take
                missing &= np.logical_not(take)
        if np.any(missing):
            hole = missing.astype(np.uint8) * 255
            if int(np.count_nonzero(np.logical_not(missing))) < 2:
                raise ValueError("synthetic transform left no pixels for completion")
            input_array[index] = cv2.inpaint(
                input_array[index], hole, 3.0, cv2.INPAINT_TELEA
            )
            generated_array[index] = missing

    metadata: dict[str, Any] = {
        "schema_version": "task544-fullframe-overscan/1",
        "augmentation": "FullFrame-Overscan-Synthetic",
        "candidate_id": candidate_id,
        "parent_source_id": parent_source_id,
        "source_uri": source_uri,
        "seed": seed,
        "geometry": {
            "width": width,
            "height": height,
            "frame_count": frame_count,
        },
        "crop_ratio": 0.0,
        "canvas_policy": "input_resolution_preserved",
        "target_policy": "target_frames_are_exact_parent_stable_frames",
        "temporal_radius": temporal_radius,
        "camera_path": path,
        "flow_direction": [pose["flow_direction"] for pose in path],
        "boundary_provenance": {
            "valid_mask": "masks.npz:valid_mask",
            "border_mask": "masks.npz:border_mask",
            "temporal_reused_mask": "masks.npz:temporal_reused_mask",
            "generated_mask": "masks.npz:generated_mask",
            "temporal_reuse_rule": "nearest transformed neighbor within temporal_radius",
            "unseen_boundary_rule": "procedural OpenCV Telea inpaint; not real source pixels",
        },
    }
    return OverscanResult(
        input_frames=input_array,
        target_frames=frames.copy(),
        valid_mask=valid_array,
        border_mask=border_array,
        temporal_reused_mask=reused_array,
        generated_mask=generated_array,
        metadata=metadata,
    )


def write_overscan_bundle(result: OverscanResult, output_dir: Path) -> Path:
    """Write a create-only auxiliary bundle with exact arrays and provenance."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"synthetic bundle already exists: {destination}")
    destination.mkdir(parents=True)
    np.save(destination / "input_frames.npy", result.input_frames)
    np.save(destination / "target_frames.npy", result.target_frames)
    np.savez_compressed(
        destination / "masks.npz",
        valid_mask=result.valid_mask,
        border_mask=result.border_mask,
        temporal_reused_mask=result.temporal_reused_mask,
        generated_mask=result.generated_mask,
    )
    (destination / "metadata.json").write_text(
        json.dumps(result.metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
