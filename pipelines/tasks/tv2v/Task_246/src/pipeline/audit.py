"""Decoded task-specific Input/Target relationship audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .render import (
    load_clean_image,
    rasterize_material_mask,
    render_camera_motion,
    render_input_frames,
)
from .source import Candidate


def _decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"could not decode {path}")
    return frames


def audit_pair(candidate: Candidate, input_path: Path, target_path: Path) -> dict[str, Any]:
    inputs = _decode(input_path)
    targets = _decode(target_path)
    if len(inputs) != len(targets):
        raise ValueError(f"{candidate.sample_id}: Input/Target frame count differs")
    clean = load_clean_image(candidate.image_path)
    height, width = inputs[0].shape[:2]
    clean = clean[:height, :width]
    mask = rasterize_material_mask(candidate, width, height)
    clean_inputs, expected_masks = render_camera_motion(clean, mask)
    expected_inputs = render_input_frames(clean_inputs, expected_masks)
    source_mae = max(
        float(np.abs(observed.astype(np.int16) - expected.astype(np.int16)).mean())
        for observed, expected in zip(inputs, expected_inputs, strict=True)
    )
    input_temporal_mae = max(
        float(np.abs(frame.astype(np.int16) - inputs[0].astype(np.int16)).mean())
        for frame in inputs[1:]
    )
    first_target_mae = float(
        np.abs(targets[0].astype(np.int16) - inputs[0].astype(np.int16)).mean()
    )
    target_temporal_mae = float(
        np.abs(targets[-1].astype(np.int16) - targets[0].astype(np.int16)).mean()
    )
    final_difference = np.abs(
        targets[-1].astype(np.int16) - inputs[-1].astype(np.int16)
    ).mean(axis=2)
    final_region = final_difference[expected_masks[-1] > 0]
    if final_region.size == 0:
        raise ValueError(f"{candidate.sample_id}: Target material region is not visible in final frame")
    inside_mae = float(final_region.mean())
    if not np.isfinite(inside_mae):
        raise ValueError(f"{candidate.sample_id}: Target material-region audit is not finite")
    if source_mae >= 8.0:
        raise ValueError(f"{candidate.sample_id}: Input does not preserve the clean source")
    if input_temporal_mae <= 2.0:
        raise ValueError(f"{candidate.sample_id}: Input lacks visible camera motion")
    if first_target_mae <= 1.0 or target_temporal_mae <= 1.0:
        raise ValueError(f"{candidate.sample_id}: Target lacks visible progressive transformation")
    if inside_mae <= 8.0:
        raise ValueError(f"{candidate.sample_id}: Target material region is not visibly changed")
    return {
        "decoded_frames": len(inputs),
        "input_source_mae": round(source_mae, 6),
        "input_temporal_mae": round(input_temporal_mae, 6),
        "first_input_target_mae": round(first_target_mae, 6),
        "target_temporal_mae": round(target_temporal_mae, 6),
        "final_inside_mask_mae": round(inside_mae, 6),
        "input_region_annotated": True,
        "input_has_camera_motion": True,
        "target_is_progressive": True,
        "input_target_distinct": True,
    }
