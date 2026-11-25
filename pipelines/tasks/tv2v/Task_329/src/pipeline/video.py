"""Deterministic video decode, resize, motion tracking, overlay, and encode."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    ENCODER_MACRO_BLOCK_SIZE,
    MIN_VISUAL_ARROW_LENGTH,
    OUTPUT_FRAMES,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    TRACKING_DIFFERENCE_THRESHOLD,
    TRACKING_MIN_PIXELS,
    TRACKING_MOTION_WINDOW,
    TRACKING_SMOOTHING_PASSES,
    VISUAL_DIRECTION_WINDOW,
    ZERO_VECTOR_EPSILON,
)
from .motion import (
    aligned_position_indices, finite_differences_at_times, local_polynomial_motion,
    magnitudes, smooth_points, uniform_indices,
)

CYAN = (0, 225, 255)
MAGENTA = (255, 75, 220)


def decode_rgb(path: Path) -> tuple[list[np.ndarray], float]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        width, height = metadata["size"]
        frames = [
            np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3)).copy()
            for payload in reader
        ]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no decodable frames: {path}")
    return frames, float(metadata["fps"])


def resize_frame(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(frame, "RGB")
    image = image.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def write_video(path: Path, frames: Sequence[np.ndarray], fps: float) -> None:
    import imageio_ffmpeg

    if len(frames) != OUTPUT_FRAMES:
        raise ValueError(f"expected {OUTPUT_FRAMES} output frames, found {len(frames)}")
    writer = imageio_ffmpeg.write_frames(
        str(path), (OUTPUT_WIDTH, OUTPUT_HEIGHT), fps=fps,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=ENCODER_MACRO_BLOCK_SIZE,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3):
                raise ValueError(f"unexpected output frame shape: {frame.shape}")
            writer.send(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        writer.close()


def _difference_mask(rgb: np.ndarray, red2: np.ndarray) -> np.ndarray:
    difference = np.max(np.abs(rgb.astype(np.int16) - red2.astype(np.int16)), axis=2)
    mask = difference >= TRACKING_DIFFERENCE_THRESHOLD
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    neighbor_count = sum(
        padded[y:y + mask.shape[0], x:x + mask.shape[1]].astype(np.uint8)
        for y in range(3)
        for x in range(3)
    )
    cleaned = mask & (neighbor_count >= 3)
    if int(np.count_nonzero(cleaned)) >= TRACKING_MIN_PIXELS:
        return cleaned
    if int(np.count_nonzero(mask)) >= TRACKING_MIN_PIXELS:
        return mask
    raise ValueError("RGB/red2 difference does not contain a trackable object")


def _robust_mask_center(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("object mask is empty")
    return float(np.median(xs)), float(np.median(ys))


def _nearest_mask_point(mask: np.ndarray, point: Sequence[float]) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    distances = (xs - float(point[0])) ** 2 + (ys - float(point[1])) ** 2
    nearest = int(np.argmin(distances))
    return float(xs[nearest]), float(ys[nearest])


def _track_object_motion(
    rgb_frames: Sequence[np.ndarray],
    red2_frames: Sequence[np.ndarray],
    times: Sequence[float],
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[np.ndarray],
    dict[str, float],
]:
    if (
        len(rgb_frames) < 2
        or len(rgb_frames) != len(red2_frames)
        or len(rgb_frames) != len(times)
    ):
        raise ValueError("tracking frames and times must be non-empty and equal length")
    masks = [_difference_mask(rgb, red2) for rgb, red2 in zip(rgb_frames, red2_frames)]
    raw_centers = [_robust_mask_center(mask) for mask in masks]
    smoothed_centers = smooth_points(raw_centers, passes=TRACKING_SMOOTHING_PASSES)
    anchors = [
        _nearest_mask_point(mask, center)
        for mask, center in zip(masks, smoothed_centers)
    ]
    velocity, acceleration = local_polynomial_motion(
        smoothed_centers, times, window=TRACKING_MOTION_WINDOW
    )
    median_step = float(np.median(np.diff(np.asarray(times, dtype=np.float64))))
    fitting_span = median_step * (TRACKING_MOTION_WINDOW - 1)
    noise_floors = {
        "velocity": 1.0 / fitting_span,
        "acceleration": 2.0 / (fitting_span * fitting_span),
    }

    return (
        anchors,
        velocity,
        acceleration,
        masks,
        noise_floors,
    )


def _preserve_resolved_clip_vectors(
    vectors: Sequence[Sequence[float]], threshold: float
) -> list[tuple[float, float]]:
    if max(math.hypot(float(vector[0]), float(vector[1])) for vector in vectors) <= threshold:
        return [(0.0, 0.0)] * len(vectors)
    return [
        (0.0, 0.0)
        if math.hypot(float(vector[0]), float(vector[1])) <= ZERO_VECTOR_EPSILON
        else (float(vector[0]), float(vector[1]))
        for vector in vectors
    ]


def _unit(vector: Sequence[float]) -> tuple[float, float] | None:
    dx, dy = float(vector[0]), float(vector[1])
    magnitude = math.hypot(dx, dy)
    if magnitude <= ZERO_VECTOR_EPSILON:
        return None
    return dx / magnitude, dy / magnitude


def _local_direction(
    vectors: Sequence[Sequence[float]], index: int, confidence_floor: float
) -> tuple[float, float] | None:
    radius = VISUAL_DIRECTION_WINDOW // 2
    start = max(0, index - radius)
    stop = min(len(vectors), index + radius + 1)
    dx = dy = 0.0
    for candidate_index in range(start, stop):
        candidate = vectors[candidate_index]
        if math.hypot(float(candidate[0]), float(candidate[1])) <= confidence_floor:
            continue
        direction = _unit(candidate)
        if direction is None:
            continue
        weight = 1.0 / (1.0 + abs(candidate_index - index))
        dx += direction[0] * weight
        dy += direction[1] * weight
    return _unit((dx, dy))


def _visual_vectors(
    image_vectors: Sequence[Sequence[float]],
    semantic_vectors: Sequence[Sequence[float]],
    anchors: Sequence[Sequence[float]],
    confidence_floor: float,
    *,
    allow_net_displacement_fallback: bool,
) -> list[tuple[float, float]]:
    if len(image_vectors) != len(semantic_vectors) or len(image_vectors) != len(anchors):
        raise ValueError("visual vector inputs must have equal length")
    net_direction = _unit(
        (
            float(anchors[-1][0]) - float(anchors[0][0]),
            float(anchors[-1][1]) - float(anchors[0][1]),
        )
    )
    output: list[tuple[float, float]] = []
    for index, semantic in enumerate(semantic_vectors):
        semantic_magnitude = math.hypot(float(semantic[0]), float(semantic[1]))
        if semantic_magnitude <= ZERO_VECTOR_EPSILON:
            output.append((0.0, 0.0))
            continue
        direction = _local_direction(image_vectors, index, confidence_floor)
        if direction is None and allow_net_displacement_fallback:
            direction = net_direction
        if direction is None:
            direction = _unit(semantic)
        if direction is None:
            raise ValueError("nonzero semantic vector has no renderable direction")
        output.append(
            (direction[0] * semantic_magnitude, direction[1] * semantic_magnitude)
        )
    return output


def _arrow(
    draw: ImageDraw.ImageDraw,
    origin: tuple[float, float],
    vector: Sequence[float],
    color: tuple[int, int, int],
    reference_magnitude: float,
    zero_label: str,
    zero_label_offset: tuple[int, int],
    font: ImageFont.ImageFont,
) -> None:
    dx, dy = float(vector[0]), float(vector[1])
    magnitude = math.hypot(dx, dy)
    if magnitude <= ZERO_VECTOR_EPSILON:
        draw.ellipse(
            (origin[0] - 3, origin[1] - 3, origin[0] + 3, origin[1] + 3),
            outline=color,
            width=2,
        )
        draw.text(
            (origin[0] + zero_label_offset[0], origin[1] + zero_label_offset[1]),
            zero_label,
            font=font,
            fill=color,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )
        return
    normalized = min(1.0, magnitude / max(reference_magnitude, ZERO_VECTOR_EPSILON))
    arrow_length = MIN_VISUAL_ARROW_LENGTH + 38.0 * math.sqrt(normalized)
    scale = arrow_length / magnitude
    end = (origin[0] + dx * scale, origin[1] + dy * scale)
    draw.line((origin, end), fill=color, width=3)
    angle = math.atan2(end[1] - origin[1], end[0] - origin[0])
    for offset in (-0.55, 0.55):
        tip = (end[0] - 9 * math.cos(angle + offset), end[1] - 9 * math.sin(angle + offset))
        draw.line((end, tip), fill=color, width=3)


def render_pair(
    rgb_path: Path,
    red2_path: Path,
    coefficient: float,
    level: str,
    position_series: Sequence[Sequence[float]] | None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, object]]:
    rgb_frames, source_fps = decode_rgb(rgb_path)
    red2_frames, red2_fps = decode_rgb(red2_path)
    if len(rgb_frames) != len(red2_frames):
        raise ValueError("RGB/red2 frame-count mismatch")
    if abs(source_fps - red2_fps) > 1e-6:
        raise ValueError("RGB/red2 FPS mismatch")
    indices = uniform_indices(len(rgb_frames), OUTPUT_FRAMES)
    output_fps = (OUTPUT_FRAMES - 1) * source_fps / (len(rgb_frames) - 1)
    resized_rgb = [resize_frame(rgb_frames[index]) for index in indices]
    resized_red2 = [resize_frame(red2_frames[index]) for index in indices]
    selected_times = [index / source_fps for index in indices]
    (
        anchors,
        image_velocity,
        image_acceleration,
        tracking_masks,
        motion_noise_floors,
    ) = _track_object_motion(resized_rgb, resized_red2, selected_times)

    if position_series is not None:
        position_indices = aligned_position_indices(
            len(rgb_frames), len(position_series), indices
        )
        selected_positions = [position_series[index] for index in position_indices]
        numeric_velocity, numeric_acceleration = finite_differences_at_times(
            selected_positions, selected_times
        )
        units = "world-units/s"
        numeric_source = "paired_simulator_positions"
    else:
        numeric_velocity = _preserve_resolved_clip_vectors(
            image_velocity, motion_noise_floors["velocity"]
        )
        numeric_acceleration = _preserve_resolved_clip_vectors(
            image_acceleration, motion_noise_floors["acceleration"]
        )
        units = "output-pixels/s"
        numeric_source = "tracked_image_displacement_estimate"

    speed = magnitudes(numeric_velocity)
    acceleration = magnitudes(numeric_acceleration)
    visual_velocity = _visual_vectors(
        image_velocity,
        numeric_velocity,
        anchors,
        motion_noise_floors["velocity"],
        allow_net_displacement_fallback=True,
    )
    visual_acceleration = _visual_vectors(
        image_acceleration,
        numeric_acceleration,
        anchors,
        motion_noise_floors["acceleration"],
        allow_net_displacement_fallback=False,
    )
    velocity_reference = max(speed)
    acceleration_reference = max(acceleration)
    font = ImageFont.load_default()
    targets: list[np.ndarray] = []
    for frame_index, frame in enumerate(resized_rgb):
        base = Image.fromarray(frame, "RGB")
        draw = ImageDraw.Draw(base)
        origin = anchors[frame_index]
        _arrow(
            draw, origin, visual_velocity[frame_index], CYAN,
            velocity_reference, zero_label="V0", zero_label_offset=(5, -13), font=font,
        )
        _arrow(
            draw, origin, visual_acceleration[frame_index], MAGENTA,
            acceleration_reference, zero_label="A0", zero_label_offset=(5, 3), font=font,
        )
        lines = (
            f"sliding friction: {coefficient:.3f} ({level})",
            f"speed: {speed[frame_index]:.3f} {units}",
            f"acceleration: {acceleration[frame_index]:.3f} {units}^2",
        )
        panel_width = max(draw.textlength(line, font=font) for line in lines) + 12
        panel_height = 8 + 12 * len(lines)
        draw.rectangle(
            (5, 5, 5 + panel_width, 5 + panel_height),
            fill=(0, 0, 0),
            outline=(235, 235, 235),
        )
        for line_index, line in enumerate(lines):
            draw.text((11, 9 + 12 * line_index), line, font=font, fill=(255, 255, 255))
        targets.append(np.asarray(base, dtype=np.uint8))
    diagnostics: dict[str, object] = {
        "source_frame_count": len(rgb_frames),
        "source_fps": source_fps,
        "output_fps_requested": output_fps,
        "selected_frame_indices": indices,
        "selected_source_times_seconds": selected_times,
        "motion_numeric_source": numeric_source,
        "motion_units": units,
        "max_speed": max(speed),
        "max_acceleration": max(acceleration),
        "velocity_arrow_frame_count": sum(
            value > ZERO_VECTOR_EPSILON for value in speed
        ),
        "velocity_zero_marker_frame_count": sum(
            value <= ZERO_VECTOR_EPSILON for value in speed
        ),
        "acceleration_arrow_frame_count": sum(
            value > ZERO_VECTOR_EPSILON for value in acceleration
        ),
        "acceleration_zero_marker_frame_count": sum(
            value <= ZERO_VECTOR_EPSILON for value in acceleration
        ),
        "motion_tracking": (
            f"denoised_rgb_vs_red2_object_mask_threshold_{TRACKING_DIFFERENCE_THRESHOLD}"
        ),
        "motion_anchor_policy": "nearest_current_object_mask_pixel_to_smoothed_center",
        "motion_estimator": (
            f"zero_phase_local_linear_passes_{TRACKING_SMOOTHING_PASSES}_plus_"
            f"local_quadratic_window_{TRACKING_MOTION_WINDOW}"
        ),
        "motion_visualization_policy": (
            f"semantic_magnitude_plus_local_direction_window_{VISUAL_DIRECTION_WINDOW}_"
            f"minimum_arrow_{MIN_VISUAL_ARROW_LENGTH:g}px_clip_resolved_real_motion_"
            "exact_zero_V0_A0"
        ),
        "velocity_noise_floor_output_pixels_per_second": motion_noise_floors["velocity"],
        "acceleration_noise_floor_output_pixels_per_second_squared": motion_noise_floors[
            "acceleration"
        ],
        "minimum_tracking_mask_pixels": min(
            int(np.count_nonzero(mask)) for mask in tracking_masks
        ),
    }
    if position_series is not None:
        diagnostics.update(
            {
                "position_frame_count": len(position_series),
                "selected_position_indices": position_indices,
                "position_alignment": "endpoint_uniform_round_half_to_even_max_one_frame_skew",
            }
        )
    return resized_rgb, targets, diagnostics
