"""Encode aligned RGB and dense-flow visualization videos."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import imageio_ffmpeg
import numpy as np


VALID_SIDE_INVALID_HALO_PX = 8.0


def _decoded_rgb_frames(path: Path) -> Iterable[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode video: {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def validate_flow_round_trip(
    target_path: Path,
    references: Iterable[Tuple[np.ndarray, np.ndarray, str]],
) -> dict[str, float | int]:
    """Apply the Gate A-approved decoded H.264 tolerances to every target frame."""
    decoded = iter(_decoded_rgb_frames(target_path))
    frame_count = boundary_risk_pixels = checked_hsv_pixels = invalid_blocks = 0
    minimum_psnr = float("inf")
    maximum_hue_error = maximum_saturation_error = maximum_value_error = 0
    maximum_invalid_channel = 0
    psnr_violations = 0
    hue_violations = saturation_violations = value_violations = invalid_block_violations = 0
    for reference, invalid, frame_id in references:
        actual = next(decoded, None)
        if actual is None or actual.shape != reference.shape:
            raise ValueError(f"decoded target frame missing/shape mismatch at {frame_id}")
        frame_count += 1
        mse = float(np.mean((actual.astype(np.float32) - reference.astype(np.float32)) ** 2))
        psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0 ** 2) / mse))
        minimum_psnr = min(minimum_psnr, psnr)
        psnr_violations += int(psnr < 25.0)

        height, width = invalid.shape
        if height % 2 or width % 2:
            raise ValueError("yuv420p boundary analysis requires even geometry")
        ycrcb = cv2.cvtColor(reference, cv2.COLOR_RGB2YCrCb)
        invalid_blocks_mask = invalid.reshape(height // 2, 2, width // 2, 2)
        invalid_distance = cv2.distanceTransform(invalid.astype(np.uint8), cv2.DIST_L2, 3)
        interior_invalid = invalid_distance >= 16.0
        interior_blocks = interior_invalid.reshape(height // 2, 2, width // 2, 2)
        all_invalid_blocks = interior_blocks.all(axis=(1, 3))
        mixed_invalid_blocks = invalid_blocks_mask.any(axis=(1, 3)) & ~all_invalid_blocks
        chroma = ycrcb[..., 1:].reshape(height // 2, 2, width // 2, 2, 2)
        chroma_span = chroma.max(axis=(1, 3)).astype(np.int16) - chroma.min(axis=(1, 3)).astype(np.int16)
        high_chroma_blocks = (chroma_span > 32).any(axis=2)
        boundary_blocks = mixed_invalid_blocks | high_chroma_blocks
        boundary_pixels = np.repeat(np.repeat(boundary_blocks, 2, axis=0), 2, axis=1)
        valid_distance_to_invalid = cv2.distanceTransform(
            (~invalid).astype(np.uint8), cv2.DIST_L2, 3
        )
        valid_side_invalid_halo = (
            (~invalid) & (valid_distance_to_invalid <= VALID_SIDE_INVALID_HALO_PX)
        )
        boundary_pixels |= valid_side_invalid_halo
        boundary_risk_pixels += int(boundary_pixels.sum())

        reference_hsv = cv2.cvtColor(reference, cv2.COLOR_RGB2HSV).astype(np.int16)
        actual_hsv = cv2.cvtColor(actual, cv2.COLOR_RGB2HSV).astype(np.int16)
        check = (~invalid) & (~boundary_pixels) & (reference_hsv[..., 1] >= 32)
        hue_delta = np.abs(actual_hsv[..., 0] - reference_hsv[..., 0])
        hue_error = np.minimum(hue_delta, 180 - hue_delta)
        saturation_error = np.abs(actual_hsv[..., 1] - reference_hsv[..., 1])
        value_error = np.abs(actual_hsv[..., 2] - reference_hsv[..., 2])
        checked_hsv_pixels += int(check.sum())
        if check.any():
            maximum_hue_error = max(maximum_hue_error, int(hue_error[check].max()))
            maximum_saturation_error = max(maximum_saturation_error, int(saturation_error[check].max()))
            maximum_value_error = max(maximum_value_error, int(value_error[check].max()))
            hue_violations += int((hue_error[check] > 6).sum())
            saturation_violations += int((saturation_error[check] > 18).sum())
            value_violations += int((value_error[check] > 16).sum())

        for row, column in np.argwhere(all_invalid_blocks):
            block = actual[row * 2 : row * 2 + 2, column * 2 : column * 2 + 2]
            invalid_blocks += 1
            maximum_invalid_channel = max(maximum_invalid_channel, int(block.max()))
            invalid_block_violations += int((block > 8).any())
    if next(decoded, None) is not None:
        raise ValueError("decoded target contains extra frames")
    result = {
        "frames": frame_count,
        "minimum_psnr_db": minimum_psnr,
        "boundary_risk_pixels": boundary_risk_pixels,
        "checked_hsv_pixels": checked_hsv_pixels,
        "maximum_hue_error": maximum_hue_error,
        "maximum_saturation_error": maximum_saturation_error,
        "maximum_value_error": maximum_value_error,
        "all_invalid_blocks": invalid_blocks,
        "maximum_invalid_channel": maximum_invalid_channel,
        "psnr_violations": psnr_violations,
        "hue_violations": hue_violations,
        "saturation_violations": saturation_violations,
        "value_violations": value_violations,
        "invalid_block_violations": invalid_block_violations,
    }
    result["hue_violation_rate"] = hue_violations / max(checked_hsv_pixels, 1)
    result["saturation_violation_rate"] = saturation_violations / max(checked_hsv_pixels, 1)
    result["value_violation_rate"] = value_violations / max(checked_hsv_pixels, 1)
    if (
        psnr_violations
        or result["hue_violation_rate"] > 0.01
        or result["saturation_violation_rate"] > 0.01
        or result["value_violation_rate"] > 0.01
        or invalid_block_violations
    ):
        raise ValueError(f"decoded target tolerance violations: {result}")
    return result


def decode_rgb(raw: bytes, label: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {label}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_video(
    frames: Iterable[Tuple[np.ndarray, str]],
    path: Path,
    fps: float,
    *,
    crf: int = 18,
    pixel_format: str = "yuv420p",
) -> tuple[int, int, int]:
    if not 0 <= crf <= 51:
        raise ValueError("H.264 CRF must be between 0 and 51")
    if pixel_format not in {"yuv420p", "yuv444p"}:
        raise ValueError("H.264 pixel format must be yuv420p or yuv444p")
    writer = None
    frame_count = width = height = 0
    try:
        for frame, frame_id in frames:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Invalid RGB frame at {frame_id}")
            current_height, current_width = frame.shape[:2]
            if writer is None:
                width, height = current_width, current_height
                if width % 2 or height % 2:
                    raise ValueError("H.264 yuv420p output requires even dimensions")
                options = dict(
                    size=(width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                    pix_fmt_out=pixel_format,
                    output_params=["-movflags", "+faststart", "-crf", str(crf)],
                    macro_block_size=1,
                )
                writer = imageio_ffmpeg.write_frames(str(path), **options)
                writer.send(None)
            elif (current_width, current_height) != (width, height):
                raise ValueError(f"Resolution changes at frame {frame_id}")
            writer.send(frame.tobytes())
            frame_count += 1
    finally:
        if writer is not None:
            writer.close()
    if frame_count == 0:
        raise ValueError("Cannot encode an empty sequence")
    return frame_count, width, height
