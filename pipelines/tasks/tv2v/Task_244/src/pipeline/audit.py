"""Independent decoded-frame audit for Task 244 outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.base import validate_sample

from .config import MASK_THRESHOLD
from .render import label_panel_bounds
from .source import Candidate


@dataclass(frozen=True)
class OverlayAudit:
    """Decoded evidence that one Target follows its official mask."""

    frame_count: int
    empty_mask_frames: int
    normalized_input_mae: float
    overlay_inside_mae: float
    outside_overlay_mae: float
    green_gain: float
    minimum_label_border_fraction: float
    mask_coverage_mean: float
    mask_coverage_max: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _green_border_fraction(frame: np.ndarray, bounds: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bounds
    border = np.concatenate(
        (
            frame[y0 : y0 + 2, x0 : x1 + 1].reshape(-1, 3),
            frame[max(y0, y1 - 1) : y1 + 1, x0 : x1 + 1].reshape(-1, 3),
            frame[y0 : y1 + 1, x0 : x0 + 2].reshape(-1, 3),
            frame[y0 : y1 + 1, max(x0, x1 - 1) : x1 + 1].reshape(-1, 3),
        )
    ).astype(np.int16)
    green = border[:, 1]
    green_pixels = (green > 150) & (green - border[:, 0] > 40) & (
        green - border[:, 2] > 40
    )
    return float(green_pixels.mean())


def audit_candidate_output(
    candidate: Candidate,
    sample_directory: Path,
    *,
    expected_commit: str,
) -> OverlayAudit:
    """Completely decode and verify one official-mask overlay sample."""

    sample_dir = Path(sample_directory)
    measured = validate_sample(
        sample_dir,
        expected_sample_id=candidate.sample_id,
        expected_commit=expected_commit,
    )
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    optional = metadata["optional"]
    expected_optional = {
        "manipulation_method": candidate.method,
        "target_original_video_id": candidate.target_original_id,
        "source_original_video_id": candidate.source_original_id,
    }
    for key, value in expected_optional.items():
        if optional.get(key) != value:
            raise ValueError(f"{candidate.sample_id}: metadata {key} mismatch")

    paths = (
        candidate.video_path,
        candidate.mask_path,
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
    )
    streams = [cv2.VideoCapture(str(path)) for path in paths]
    if not all(stream.isOpened() for stream in streams):
        for stream in streams:
            stream.release()
        raise ValueError(f"{candidate.sample_id}: could not open all audit streams")

    frame_count = 0
    empty_frames = 0
    nonempty_frames = 0
    normalized_sum = 0.0
    inside_sum = 0.0
    outside_sum = 0.0
    green_gain_sum = 0.0
    coverage_sum = 0.0
    coverage_max = 0.0
    minimum_label_fraction = 1.0
    method = optional["manipulation_method"]
    try:
        while True:
            records = [stream.read() for stream in streams]
            states = [ok for ok, _ in records]
            if not any(states):
                break
            if not all(states):
                raise ValueError(
                    f"{candidate.sample_id}: streams end differently at {frame_count}"
                )
            original, mask_frame, canonical_input, target = [
                frame for _, frame in records
            ]
            if not (
                original.shape
                == mask_frame.shape
                == canonical_input.shape
                == target.shape
            ):
                raise ValueError(
                    f"{candidate.sample_id}: frame shape mismatch at {frame_count}"
                )
            gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
            binary = gray >= MASK_THRESHOLD
            coverage = float(np.count_nonzero(binary)) / float(binary.size)
            coverage_sum += coverage
            coverage_max = max(coverage_max, coverage)
            bounds = label_panel_bounds(target.shape[1], target.shape[0], method)
            minimum_label_fraction = min(
                minimum_label_fraction, _green_border_fraction(target, bounds)
            )

            canonical_i16 = canonical_input.astype(np.int16)
            target_i16 = target.astype(np.int16)
            normalized_sum += float(
                np.abs(original.astype(np.int16) - canonical_i16).mean()
            )
            difference = np.abs(target_i16 - canonical_i16).mean(axis=2)
            excluded = cv2.dilate(
                binary.astype(np.uint8), np.ones((9, 9), np.uint8)
            ).astype(bool)
            x0, y0, x1, y1 = bounds
            excluded[y0 : y1 + 1, x0 : x1 + 1] = True
            outside_sum += float(difference[~excluded].mean())
            if binary.any():
                nonempty_frames += 1
                inside_sum += float(difference[binary].mean())
                delta = target.astype(np.float32) - canonical_input.astype(np.float32)
                green_gain_sum += float(
                    (
                        delta[..., 1]
                        - (delta[..., 0] + delta[..., 2]) / 2.0
                    )[binary].mean()
                )
            else:
                empty_frames += 1
            frame_count += 1
    finally:
        for stream in streams:
            stream.release()

    if frame_count == 0 or nonempty_frames == 0:
        raise ValueError(f"{candidate.sample_id}: empty audit result")
    if frame_count != measured["input"]["num_frames"]:
        raise ValueError(f"{candidate.sample_id}: decoded frame count mismatch")
    result = OverlayAudit(
        frame_count=frame_count,
        empty_mask_frames=empty_frames,
        normalized_input_mae=round(normalized_sum / frame_count, 6),
        overlay_inside_mae=round(inside_sum / nonempty_frames, 6),
        outside_overlay_mae=round(outside_sum / frame_count, 6),
        green_gain=round(green_gain_sum / nonempty_frames, 6),
        minimum_label_border_fraction=round(minimum_label_fraction, 6),
        mask_coverage_mean=round(coverage_sum / frame_count, 12),
        mask_coverage_max=round(coverage_max, 12),
    )
    if result.empty_mask_frames != optional["official_mask_empty_frame_count"]:
        raise ValueError(f"{candidate.sample_id}: empty-mask count mismatch")
    if result.mask_coverage_mean != optional["official_mask_coverage_mean"]:
        raise ValueError(f"{candidate.sample_id}: mean mask coverage mismatch")
    if result.mask_coverage_max != optional["official_mask_coverage_max"]:
        raise ValueError(f"{candidate.sample_id}: maximum mask coverage mismatch")
    if result.normalized_input_mae >= 10.0:
        raise ValueError(f"{candidate.sample_id}: normalized Input changed excessively")
    if result.overlay_inside_mae <= result.outside_overlay_mae * 2.0:
        raise ValueError(f"{candidate.sample_id}: overlay is not localized to mask")
    if result.outside_overlay_mae >= 8.0:
        raise ValueError(f"{candidate.sample_id}: non-mask content changed excessively")
    if result.green_gain <= 20.0:
        raise ValueError(f"{candidate.sample_id}: mask lacks required green gain")
    if result.minimum_label_border_fraction < 0.45:
        raise ValueError(f"{candidate.sample_id}: persistent label border is absent")
    return result
