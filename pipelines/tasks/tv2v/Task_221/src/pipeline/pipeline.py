"""Build deterministic velocity-overlay targets from official Kubric MOVi records."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import TaskSample, validate_sample, write_sample
from .config import (
    DISPLAY_SIZE, EXPECTED_FULL_UNITS, EXPECTED_SOURCE_UNITS, FPS, FRAME_COUNT, PIPELINE_NAME,
    PIPELINE_VERSION, MARKER_EDGE_MARGIN_SOURCE_PIXELS, PROMPT,
    RAW_INVENTORY_SHA256, RAW_PAYLOAD_BYTES, RAW_PAYLOAD_FILES, RAW_PREFIX,
    SOURCE_QUALITY_CENSUS_DIGEST, SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS,
    SOURCE_QUALITY_RGB_MAX_THRESHOLD, SOURCE_SIZE, SPLIT_COUNTS, SPLIT_ORDER,
    TASK_ID, TASK_NAME, VARIANTS, VISIBILITY_THRESHOLD,
)

LINEAR_COLOR = (0, 225, 255)
ANGULAR_COLOR = (255, 75, 220)
INSTANCE_COLORS = (
    (255, 205, 70), (95, 220, 135), (255, 125, 85), (130, 170, 255),
    (205, 130, 255), (255, 110, 160), (80, 220, 210), (230, 230, 110),
)
CENTER_FALLBACK_THRESHOLD = 0.05
CENTER_MARKER_RADIUS_OUTPUT_PIXELS = 4.0
LABEL_LEADER_WIDTH_OUTPUT_PIXELS = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


FONT = load_font(13)
SMALL_FONT = load_font(11)


@dataclass(frozen=True)
class SourceRef:
    ordinal: int
    source_ordinal: int
    variant: str
    local_ordinal: int
    split: str
    split_index: int


@dataclass(frozen=True)
class ProjectionConvention:
    quaternion_order: str
    rotation_role: str
    sign_x: int
    sign_y: int


CANONICAL_PROJECTION = ProjectionConvention(
    quaternion_order="wxyz",
    rotation_role="camera_to_world",
    sign_x=-1,
    sign_y=1,
)


def source_inventory() -> list[SourceRef]:
    per_variant: dict[str, list[tuple[str, int]]] = {}
    for variant in VARIANTS:
        refs: list[tuple[str, int]] = []
        for split in SPLIT_ORDER:
            refs.extend((split, index) for index in range(SPLIT_COUNTS[variant].get(split, 0)))
        per_variant[variant] = refs
    result: list[SourceRef] = []
    max_count = max(len(refs) for refs in per_variant.values())
    for local_ordinal in range(max_count):
        for variant in VARIANTS:
            refs = per_variant[variant]
            if local_ordinal < len(refs):
                split, split_index = refs[local_ordinal]
                result.append(
                    SourceRef(
                        ordinal=len(result),
                        source_ordinal=len(result),
                        variant=variant,
                        local_ordinal=local_ordinal,
                        split=split,
                        split_index=split_index,
                    )
                )
    if len(result) != EXPECTED_SOURCE_UNITS:
        raise ValueError("source inventory count differs from frozen MOVi split counts")
    return result


def candidate_inventory() -> list[SourceRef]:
    excluded = set(SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS)
    result: list[SourceRef] = []
    for ref in source_inventory():
        if ref.source_ordinal in excluded:
            continue
        result.append(
            SourceRef(
                ordinal=len(result),
                source_ordinal=ref.source_ordinal,
                variant=ref.variant,
                local_ordinal=ref.local_ordinal,
                split=ref.split,
                split_index=ref.split_index,
            )
        )
    if len(result) != EXPECTED_FULL_UNITS:
        raise ValueError("quality-filtered candidate inventory count differs")
    if [item.ordinal for item in result] != list(range(EXPECTED_FULL_UNITS)):
        raise ValueError("quality-filtered candidate ordinals are not continuous")
    return result


def source_quality_statistics(sample: dict[str, Any]) -> dict[str, Any]:
    video = np.asarray(sample["video"])
    expected_shape = (FRAME_COUNT, SOURCE_SIZE, SOURCE_SIZE, 3)
    if video.shape != expected_shape or video.dtype != np.uint8:
        raise ValueError(
            f"unexpected official RGB tensor: shape={video.shape} dtype={video.dtype}"
        )
    return {
        "policy": "exclude_only_if_entire_official_clip_rgb_max_at_or_below_threshold",
        "rgb_max_threshold": SOURCE_QUALITY_RGB_MAX_THRESHOLD,
        "rgb_min": int(video.min()),
        "rgb_max": int(video.max()),
        "rgb_mean": float(video.mean()),
        "rgb_std": float(video.std()),
        "full_source_census_digest": SOURCE_QUALITY_CENSUS_DIGEST,
    }


def select_ordinals(
    count: int, ordinals: list[int] | None, num_samples: int | None
) -> list[int]:
    selected = ordinals if ordinals is not None else list(
        range(min(count, num_samples if num_samples is not None else count))
    )
    if len(selected) != len(set(selected)) or any(value < 0 or value >= count for value in selected):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def validate_raw_inventory(inventory_path: Path, raw_root: Path) -> dict[str, Any]:
    if sha256_file(inventory_path) != RAW_INVENTORY_SHA256:
        raise ValueError("official GCS inventory SHA-256 mismatch")
    files = [path for path in raw_root.rglob("*") if path.is_file()]
    observed_bytes = sum(path.stat().st_size for path in files)
    if len(files) != RAW_PAYLOAD_FILES or observed_bytes != RAW_PAYLOAD_BYTES:
        raise ValueError(
            f"Raw payload mismatch: files={len(files)} bytes={observed_bytes}"
        )
    return {
        "inventory_sha256": RAW_INVENTORY_SHA256,
        "payload_files": len(files),
        "payload_bytes": observed_bytes,
    }


def quaternion_matrix(quaternion: np.ndarray, order: str) -> np.ndarray:
    values = np.asarray(quaternion, dtype=np.float64)
    if order == "wxyz":
        w, x, y, z = values
    elif order == "xyzw":
        x, y, z, w = values
    else:
        raise ValueError(order)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def project_point(
    point_world: np.ndarray,
    camera_position: np.ndarray,
    camera_quaternion: np.ndarray,
    field_of_view: float,
    convention: ProjectionConvention,
) -> np.ndarray | None:
    rotation = quaternion_matrix(camera_quaternion, convention.quaternion_order)
    relative = np.asarray(point_world, dtype=np.float64) - np.asarray(
        camera_position, dtype=np.float64
    )
    point_camera = (
        rotation.T @ relative
        if convention.rotation_role == "camera_to_world"
        else rotation @ relative
    )
    if abs(point_camera[2]) < 1e-8:
        return None
    fov = float(field_of_view)
    if fov > math.pi:
        fov = math.radians(fov)
    focal = 0.5 / math.tan(fov / 2.0)
    return np.array(
        [
            0.5 + convention.sign_x * focal * point_camera[0] / point_camera[2],
            0.5 + convention.sign_y * focal * point_camera[1] / point_camera[2],
        ]
    )


def segmentation_statistics(
    segmentation: np.ndarray, instance_count: int
) -> tuple[np.ndarray, np.ndarray]:
    frames, height, width = segmentation.shape
    centers = np.full((instance_count, frames, 2), np.nan, dtype=np.float64)
    pixel_counts = np.zeros((instance_count, frames), dtype=np.int64)
    for instance_index in range(instance_count):
        for frame_index in range(frames):
            ys, xs = np.where(segmentation[frame_index] == instance_index + 1)
            pixel_counts[instance_index, frame_index] = len(xs)
            if len(xs):
                centers[instance_index, frame_index] = (
                    float(xs.mean()) / max(width - 1, 1),
                    float(ys.mean()) / max(height - 1, 1),
                )
    return pixel_counts, centers


def segmentation_centers(segmentation: np.ndarray, instance_count: int) -> np.ndarray:
    return segmentation_statistics(segmentation, instance_count)[1]


def resolve_image_position_order(
    sample: dict[str, Any], visible_centroids: np.ndarray | None = None,
) -> tuple[np.ndarray, str, float | None]:
    raw_positions = np.asarray(sample["instances"]["image_positions"], dtype=np.float64)
    centers = visible_centroids
    if centers is None:
        segmentation = np.asarray(sample["segmentations"])[..., 0]
        centers = segmentation_centers(segmentation, raw_positions.shape[0])
    errors: dict[str, float | None] = {}
    for order, candidate in (("xy", raw_positions), ("yx", raw_positions[..., ::-1])):
        valid = np.all(np.isfinite(centers), axis=-1) & np.all(
            np.isfinite(candidate), axis=-1
        )
        distances = np.linalg.norm(candidate - centers, axis=-1)
        values = distances[valid]
        errors[order] = float(np.median(values)) if len(values) else None
    finite_errors = {
        order: error for order, error in errors.items() if error is not None
    }
    order = min(finite_errors, key=finite_errors.get) if finite_errors else "xy"
    return raw_positions if order == "xy" else raw_positions[..., ::-1], order, errors[order]


def resolve_visible_centers(
    sample: dict[str, Any],
    visible_pixel_counts: np.ndarray | None = None,
    visible_centroids: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Use official centers only when they agree with the visible segmentation."""
    instance_count = np.asarray(sample["instances"]["image_positions"]).shape[0]
    if visible_pixel_counts is None or visible_centroids is None:
        segmentation = np.asarray(sample["segmentations"])[..., 0]
        computed_counts, computed_centroids = segmentation_statistics(
            segmentation, instance_count
        )
        if visible_pixel_counts is None:
            visible_pixel_counts = computed_counts
        if visible_centroids is None:
            visible_centroids = computed_centroids
    official_centers, order, order_error = resolve_image_position_order(
        sample, visible_centroids
    )
    if official_centers.shape[:2] != visible_pixel_counts.shape:
        raise ValueError("official image-position and segmentation-count shapes differ")
    centers = official_centers.copy()
    official_count = fallback_count = unresolved_count = 0
    max_fallback_distance = 0.0
    for instance_index in range(visible_pixel_counts.shape[0]):
        for frame_index in range(visible_pixel_counts.shape[1]):
            if visible_pixel_counts[instance_index, frame_index] < VISIBILITY_THRESHOLD:
                continue
            official = official_centers[instance_index, frame_index]
            visible = visible_centroids[instance_index, frame_index]
            official_finite = bool(np.all(np.isfinite(official)))
            official_on_screen = bool(
                official_finite and np.all((official >= 0.0) & (official <= 1.0))
            )
            visible_finite = bool(np.all(np.isfinite(visible)))
            distance = (
                float(np.linalg.norm(official - visible))
                if official_finite and visible_finite
                else float("inf")
            )
            if (
                official_on_screen
                and visible_finite
                and distance <= CENTER_FALLBACK_THRESHOLD
            ):
                official_count += 1
                continue
            if visible_finite:
                centers[instance_index, frame_index] = visible
                fallback_count += 1
                if math.isfinite(distance):
                    max_fallback_distance = max(max_fallback_distance, distance)
                continue
            centers[instance_index, frame_index] = np.nan
            unresolved_count += 1
    return centers, {
        "image_position_order": order,
        "median_image_position_vs_segmentation_error_normalized": order_error,
        "visible_center_policy": "official_if_segmentation_consistent_else_visible_segmentation_centroid",
        "visible_center_fallback_threshold_normalized": CENTER_FALLBACK_THRESHOLD,
        "visible_center_official_frame_count": official_count,
        "visible_center_fallback_frame_count": fallback_count,
        "visible_center_unresolved_frame_count": unresolved_count,
        "max_fallback_official_vs_segmentation_distance_normalized": max_fallback_distance,
    }


def center_edge_distances_source_pixels(centers_xy: np.ndarray) -> np.ndarray:
    """Return the selected center's distance from its closest 128x128 boundary."""
    x = centers_xy[..., 0] * (SOURCE_SIZE - 1)
    y = centers_xy[..., 1] * (SOURCE_SIZE - 1)
    return np.minimum.reduce((x, y, (SOURCE_SIZE - 1) - x, (SOURCE_SIZE - 1) - y))


def annotation_eligibility(
    visible_pixel_counts: np.ndarray, centers_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if visible_pixel_counts.shape != centers_xy.shape[:2]:
        raise ValueError("segmentation counts and selected centers shapes differ")
    finite = np.all(np.isfinite(centers_xy), axis=-1)
    threshold_mask = (visible_pixel_counts >= VISIBILITY_THRESHOLD) & finite
    edge_distances = center_edge_distances_source_pixels(centers_xy)
    eligible = threshold_mask & (
        edge_distances >= MARKER_EDGE_MARGIN_SOURCE_PIXELS
    )
    return threshold_mask, edge_distances, eligible


def projection_diagnostic(
    sample: dict[str, Any], centers_xy: np.ndarray, eligible_mask: np.ndarray
) -> tuple[float | None, int]:
    positions = np.asarray(sample["instances"]["positions"], dtype=np.float64)
    if positions.shape[:2] != eligible_mask.shape:
        raise ValueError("projection positions and eligibility shapes differ")
    camera_positions = np.asarray(sample["camera"]["positions"], dtype=np.float64)
    camera_quaternions = np.asarray(sample["camera"]["quaternions"], dtype=np.float64)
    field_of_view = float(np.asarray(sample["camera"]["field_of_view"]).reshape(-1)[0])
    errors = []
    for instance_index in range(positions.shape[0]):
        for frame_index in range(positions.shape[1]):
            if not eligible_mask[instance_index, frame_index]:
                continue
            center = centers_xy[instance_index, frame_index]
            if not np.all(np.isfinite(center)):
                continue
            projected = project_point(
                positions[instance_index, frame_index], camera_positions[frame_index],
                camera_quaternions[frame_index], field_of_view, CANONICAL_PROJECTION,
            )
            if projected is not None and np.all(np.isfinite(projected)):
                errors.append(float(np.linalg.norm(projected - center)))
    return (float(np.median(errors)) if errors else None), len(errors)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
) -> None:
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 7.0
    left = (end[0] - head * math.cos(angle - 0.55), end[1] - head * math.sin(angle - 0.55))
    right = (end[0] - head * math.cos(angle + 0.55), end[1] - head * math.sin(angle + 0.55))
    draw.polygon((end, left, right), fill=color)


def projected_delta(
    position: np.ndarray,
    vector: np.ndarray,
    scale: float,
    camera_position: np.ndarray,
    camera_quaternion: np.ndarray,
    field_of_view: float,
    convention: ProjectionConvention,
) -> np.ndarray:
    start = project_point(
        position, camera_position, camera_quaternion, field_of_view, convention
    )
    end = project_point(
        position + vector * scale,
        camera_position, camera_quaternion, field_of_view, convention,
    )
    if start is None or end is None:
        return np.zeros(2)
    return (end - start) * DISPLAY_SIZE


def assign_display_ids(
    centers_xy: np.ndarray,
    eligible_mask: np.ndarray,
    visible_pixel_counts: np.ndarray | None = None,
    edge_distances: np.ndarray | None = None,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Assign clip-local IDs at first annotation-eligible appearance."""
    if centers_xy.shape[:2] != eligible_mask.shape:
        raise ValueError("display-ID centers and eligibility shapes differ")
    if visible_pixel_counts is not None and visible_pixel_counts.shape != eligible_mask.shape:
        raise ValueError("display-ID segmentation-count shape differs")
    if edge_distances is not None and edge_distances.shape != eligible_mask.shape:
        raise ValueError("display-ID edge-distance shape differs")
    events: list[tuple[int, float, float, int]] = []
    for instance_index in range(eligible_mask.shape[0]):
        valid = eligible_mask[instance_index]
        first_frames = np.flatnonzero(valid)
        if not len(first_frames):
            continue
        frame_index = int(first_frames[0])
        center_x, center_y = centers_xy[instance_index, frame_index]
        events.append(
            (frame_index, float(center_x), float(center_y), instance_index)
        )
    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    display_ids: dict[int, int] = {}
    assignments: list[dict[str, Any]] = []
    for display_id, (frame_index, center_x, center_y, instance_index) in enumerate(
        events, start=1
    ):
        display_ids[instance_index] = display_id
        assignments.append(
            {
                "display_id": display_id,
                "source_instance_index": instance_index,
                "first_annotation_eligible_frame": frame_index,
                "first_annotation_eligible_center_xy": [center_x, center_y],
                "first_visible_segmentation_pixels": (
                    int(visible_pixel_counts[instance_index, frame_index])
                    if visible_pixel_counts is not None else None
                ),
                "first_center_edge_distance_source_pixels": (
                    float(edge_distances[instance_index, frame_index])
                    if edge_distances is not None else None
                ),
            }
        )
    return display_ids, assignments


def leader_line_endpoints(
    center: tuple[float, float],
    label_box: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Connect a marker to the nearest point of its label without crossing it."""
    box_x = float(np.clip(center[0], label_box[0], label_box[2]))
    box_y = float(np.clip(center[1], label_box[1], label_box[3]))
    direction = np.array([box_x - center[0], box_y - center[1]], dtype=np.float64)
    distance = float(np.linalg.norm(direction))
    if distance <= 1e-8:
        return center, (box_x, box_y)
    unit = direction / distance
    start = (
        float(center[0] + unit[0] * (CENTER_MARKER_RADIUS_OUTPUT_PIXELS + 1.0)),
        float(center[1] + unit[1] * (CENTER_MARKER_RADIUS_OUTPUT_PIXELS + 1.0)),
    )
    return start, (box_x, box_y)


def build_frames(
    sample: dict[str, Any], variant: str, quality: dict[str, Any] | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_video = np.asarray(sample["video"], dtype=np.uint8)
    if source_video.shape != (FRAME_COUNT, SOURCE_SIZE, SOURCE_SIZE, 3):
        raise ValueError(f"unexpected official MOVi video shape: {source_video.shape}")
    quality = quality or source_quality_statistics(sample)
    if quality["rgb_max"] <= SOURCE_QUALITY_RGB_MAX_THRESHOLD:
        raise ValueError("quality-excluded near-black source reached rendering")
    input_frames = np.repeat(np.repeat(source_video, 4, axis=1), 4, axis=2)
    target_frames = input_frames.copy()
    positions = np.asarray(sample["instances"]["positions"], dtype=np.float64)
    segmentation = np.asarray(sample["segmentations"])[..., 0]
    visible_pixel_counts, visible_centroids = segmentation_statistics(
        segmentation, positions.shape[0]
    )
    centers_xy, center_diagnostics = resolve_visible_centers(
        sample, visible_pixel_counts, visible_centroids
    )
    threshold_mask, edge_distances, eligible_mask = annotation_eligibility(
        visible_pixel_counts, centers_xy
    )
    projection = CANONICAL_PROJECTION
    projection_error, projection_comparison_count = projection_diagnostic(
        sample, centers_xy, eligible_mask
    )
    velocities = np.asarray(sample["instances"]["velocities"], dtype=np.float64)
    angular = np.asarray(sample["instances"]["angular_velocities"], dtype=np.float64)
    display_ids, display_id_assignments = assign_display_ids(
        centers_xy, eligible_mask, visible_pixel_counts, edge_distances
    )
    camera_positions = np.asarray(sample["camera"]["positions"], dtype=np.float64)
    camera_quaternions = np.asarray(sample["camera"]["quaternions"], dtype=np.float64)
    field_of_view = float(np.asarray(sample["camera"]["field_of_view"]).reshape(-1)[0])
    visible_object_frames = 0
    for frame_index in range(FRAME_COUNT):
        image = Image.fromarray(target_frames[frame_index])
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle(
            (6, 5, 506, 32), radius=7, fill=(3, 10, 18, 190),
            outline=(65, 95, 125, 230), width=1,
        )
        draw.text(
            (13, 10),
            f"{variant.upper().replace('_', '-')} · official 3D velocity GT · t={frame_index / FPS:0.2f}s",
            fill=(238, 247, 255, 255), font=FONT,
        )
        label_boxes: list[tuple[float, float, float, float]] = []
        for instance_index in range(positions.shape[0]):
            if not eligible_mask[instance_index, frame_index]:
                continue
            center_norm = centers_xy[instance_index, frame_index]
            if not np.all(np.isfinite(center_norm)):
                continue
            display_id = display_ids.get(instance_index)
            if display_id is None:
                raise ValueError("annotation-eligible object lacks a deterministic display ID")
            visible_object_frames += 1
            center = center_norm * (DISPLAY_SIZE - 1)
            start = (float(center[0]), float(center[1]))
            velocity = velocities[instance_index, frame_index]
            omega = angular[instance_index, frame_index]
            speed = float(np.linalg.norm(velocity))
            angular_speed = float(np.linalg.norm(omega))
            linear_delta = projected_delta(
                positions[instance_index, frame_index], velocity, 0.20,
                camera_positions[frame_index], camera_quaternions[frame_index],
                field_of_view, projection,
            )
            linear_norm = float(np.linalg.norm(linear_delta))
            if linear_norm > 1e-6 and speed > 1e-6:
                length = min(58.0, 10.0 + speed * 7.0)
                vector = linear_delta / linear_norm * length
                end = (
                    float(np.clip(start[0] + vector[0], 3, DISPLAY_SIZE - 4)),
                    float(np.clip(start[1] + vector[1], 35, DISPLAY_SIZE - 4)),
                )
                draw_arrow(draw, start, end, LINEAR_COLOR, width=3)
            color = INSTANCE_COLORS[(display_id - 1) % len(INSTANCE_COLORS)]
            draw.ellipse(
                (start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4),
                fill=color + (255,), outline=(0, 0, 0, 255), width=1,
            )
            if angular_speed > 1e-6:
                axis = omega / angular_speed
                axis_delta = projected_delta(
                    positions[instance_index, frame_index], axis, 0.40,
                    camera_positions[frame_index], camera_quaternions[frame_index],
                    field_of_view, projection,
                )
                axis_norm = float(np.linalg.norm(axis_delta))
                if axis_norm > 1e-6:
                    axis_vector = axis_delta / axis_norm * 22.0
                    axis_end = (
                        float(np.clip(start[0] + axis_vector[0], 3, DISPLAY_SIZE - 4)),
                        float(np.clip(start[1] + axis_vector[1], 35, DISPLAY_SIZE - 4)),
                    )
                    draw_arrow(draw, start, axis_end, ANGULAR_COLOR, width=2)
                radius = 9 + min(9, angular_speed * 0.8)
                arc_box = (
                    start[0] - radius, start[1] - radius,
                    start[0] + radius, start[1] + radius,
                )
                dominant = int(np.argmax(np.abs(omega)))
                arc = (35, 310) if omega[dominant] >= 0 else (50, 325)
                draw.arc(arc_box, *arc, fill=ANGULAR_COLOR + (255,), width=2)
            label = f"#{display_id} v{speed:.2f} w{angular_speed:.2f}"
            text_box = draw.textbbox(
                (0, 0), label, font=SMALL_FONT, stroke_width=2
            )
            label_width = text_box[2] - text_box[0]
            label_height = text_box[3] - text_box[1]
            candidates = [
                (start[0] + 7, start[1] + 7),
                (start[0] + 7, start[1] - label_height - 9),
                (start[0] - label_width - 9, start[1] + 7),
                (start[0] - label_width - 9, start[1] - label_height - 9),
            ]
            offset = (display_id - 1) % len(candidates)
            candidates = candidates[offset:] + candidates[:offset]
            label_position = (0.0, 0.0)
            label_box = (0.0, 0.0, 0.0, 0.0)
            for candidate_x, candidate_y in candidates:
                x = float(np.clip(candidate_x, 3, DISPLAY_SIZE - label_width - 5))
                y = float(np.clip(candidate_y, 35, DISPLAY_SIZE - label_height - 5))
                box = (x - 2, y - 2, x + label_width + 2, y + label_height + 2)
                overlaps = any(
                    not (
                        box[2] + 2 < other[0]
                        or box[0] - 2 > other[2]
                        or box[3] + 2 < other[1]
                        or box[1] - 2 > other[3]
                    )
                    for other in label_boxes
                )
                label_position, label_box = (x, y), box
                if not overlaps:
                    break
            label_boxes.append(label_box)
            leader_start, leader_end = leader_line_endpoints(start, label_box)
            draw.line(
                (leader_start, leader_end), fill=color + (255,),
                width=LABEL_LEADER_WIDTH_OUTPUT_PIXELS,
            )
            draw.rounded_rectangle(
                label_box, radius=3, fill=(0, 0, 0, 180),
                outline=color + (255,), width=1,
            )
            draw.text(
                label_position,
                label, fill=(255, 255, 255, 255), font=SMALL_FONT,
                stroke_width=2, stroke_fill=(0, 0, 0, 230),
            )
        target_frames[frame_index] = np.asarray(
            Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        )
    diagnostics = {
        "source_quality": quality,
        **center_diagnostics,
        "annotation_eligibility_source": "official_per_frame_segmentation_pixel_count",
        "annotation_visibility_threshold_source_pixels": VISIBILITY_THRESHOLD,
        "annotation_center_edge_margin_source_pixels": MARKER_EDGE_MARGIN_SOURCE_PIXELS,
        "segmentation_threshold_object_frames": int(np.count_nonzero(threshold_mask)),
        "edge_margin_suppressed_object_frames": int(
            np.count_nonzero(threshold_mask & ~eligible_mask)
        ),
        "annotation_eligible_object_frames": int(np.count_nonzero(eligible_mask)),
        "label_leader_width_output_pixels": LABEL_LEADER_WIDTH_OUTPUT_PIXELS,
        "projection_convention": {
            "quaternion_order": projection.quaternion_order,
            "rotation_role": projection.rotation_role,
            "sign_x": projection.sign_x,
            "sign_y": projection.sign_y,
        },
        "projection_convention_source": "frozen_from_58782_reliable_full_census",
        "median_projection_vs_visible_center_error_normalized": projection_error,
        "projection_comparison_frame_count": projection_comparison_count,
        "visible_object_frames": visible_object_frames,
        "display_id_assignments": display_id_assignments,
    }
    return input_frames, target_frames, diagnostics


def encode_video(frames: np.ndarray, output: Path) -> None:
    import imageio_ffmpeg

    height, width = frames.shape[1:3]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(FPS), "-i", "-", "-frames:v", str(FRAME_COUNT), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "1", "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT),
        "-sc_threshold", "0", "-movflags", "+faststart", "-video_track_timescale", "90000",
        "-map_metadata", "-1", str(output),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)


def scalar_value(value: Any) -> Any:
    array = np.asarray(value)
    if array.shape == ():
        result = array.item()
        return result.decode("utf-8") if isinstance(result, bytes) else result
    return array.tolist()


def variant_stream(data_dir: Path, variant: str) -> Iterator[tuple[str, int, dict[str, Any]]]:
    import tensorflow_datasets as tfds

    for split in SPLIT_ORDER:
        expected = SPLIT_COUNTS[variant].get(split, 0)
        if not expected:
            continue
        dataset = tfds.load(
            f"{variant}/128x128", data_dir=str(data_dir), split=split,
            shuffle_files=False, download=False,
        )
        observed = 0
        for split_index, sample in enumerate(tfds.as_numpy(dataset)):
            observed += 1
            yield split, split_index, sample
        if observed != expected:
            raise ValueError(f"{variant}/{split} count mismatch: {observed} != {expected}")


def group_selected_refs(
    inventory: list[SourceRef], selected: set[int]
) -> dict[tuple[str, str], dict[int, SourceRef]]:
    selected_refs = {ref.ordinal: ref for ref in inventory if ref.ordinal in selected}
    if set(selected_refs) != selected:
        raise ValueError("selected candidates are missing from logical inventory")
    grouped: dict[tuple[str, str], dict[int, SourceRef]] = {}
    for ref in selected_refs.values():
        grouped.setdefault((ref.variant, ref.split), {})[ref.split_index] = ref
    return grouped


def selected_examples(
    data_dir: Path, selected: set[int]
) -> Iterator[tuple[SourceRef, dict[str, Any]]]:
    grouped = group_selected_refs(candidate_inventory(), selected)
    import tensorflow_datasets as tfds

    for variant in VARIANTS:
        for split in SPLIT_ORDER:
            needed = grouped.get((variant, split))
            if not needed:
                continue
            dataset = tfds.load(
                f"{variant}/128x128", data_dir=str(data_dir), split=split,
                shuffle_files=False, download=False,
            )
            found: set[int] = set()
            max_index = max(needed)
            for split_index, sample in enumerate(tfds.as_numpy(dataset)):
                ref = needed.get(split_index)
                if ref is not None:
                    found.add(split_index)
                    yield ref, sample
                if split_index >= max_index:
                    break
            if found != set(needed):
                raise ValueError(
                    f"selected {variant}/{split} indices are missing: "
                    f"{sorted(set(needed) - found)}"
                )


def generate(
    data_dir: Path,
    raw_root: Path,
    raw_inventory: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    candidate_inventory_json: Path | None = None,
    verify_raw: bool = True,
) -> dict[str, Any]:
    inventory = candidate_inventory()
    selected_list = select_ordinals(len(inventory), ordinals, num_samples)
    if not selected_list:
        raise ValueError("at least one candidate is required")
    raw_audit = (
        validate_raw_inventory(raw_inventory, raw_root)
        if verify_raw
        else {"verification": "explicitly skipped for non-formal smoke test"}
    )
    if candidate_inventory_json:
        candidate_inventory_json.parent.mkdir(parents=True, exist_ok=True)
        logical = [ref.__dict__ for ref in inventory]
        candidate_inventory_json.write_text(
            json.dumps(
                {
                    "schema_version": "1.1",
                    "ordering": (
                        "round-robin MOVi-A through MOVi-F; within each variant "
                        "validation, train, test; exclude frozen source ordinals whose "
                        "complete official RGB clip has max <=16; renumber retained "
                        "candidates continuously from zero"
                    ),
                    "source_count": EXPECTED_SOURCE_UNITS,
                    "excluded_source_count": len(SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS),
                    "excluded_source_ordinals": list(
                        SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS
                    ),
                    "source_quality_rgb_max_threshold": SOURCE_QUALITY_RGB_MAX_THRESHOLD,
                    "source_quality_census_digest": SOURCE_QUALITY_CENSUS_DIGEST,
                    "candidate_count": len(logical),
                    "candidates": logical,
                }, indent=2,
            ) + "\n", encoding="utf-8",
        )
    written = skipped = 0
    seen: set[int] = set()
    for ref, sample_value in selected_examples(data_dir, set(selected_list)):
        seen.add(ref.ordinal)
        quality = source_quality_statistics(sample_value)
        if quality["rgb_max"] <= SOURCE_QUALITY_RGB_MAX_THRESHOLD:
            raise ValueError(
                "quality-excluded near-black source reached candidate generation: "
                f"canonical={ref.ordinal} source={ref.source_ordinal}"
            )
        input_frames, target_frames, diagnostics = build_frames(
            sample_value, ref.variant, quality
        )
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ref.ordinal:09d}"
        video_name = str(scalar_value(sample_value["metadata"]["video_name"]))
        optional = {
            "variant": ref.variant,
            "config": "128x128",
            "dataset_version": "1.0.0",
            "local_variant_ordinal": ref.local_ordinal,
            "source_ordinal": ref.source_ordinal,
            "split_index": ref.split_index,
            "official_video_name": video_name,
            "official_rgb_tensor_sha256": hashlib.sha256(
                np.asarray(sample_value["video"]).tobytes()
            ).hexdigest(),
            "official_positions_sha256": hashlib.sha256(
                np.asarray(sample_value["instances"]["positions"]).tobytes()
            ).hexdigest(),
            "official_velocities_sha256": hashlib.sha256(
                np.asarray(sample_value["instances"]["velocities"]).tobytes()
            ).hexdigest(),
            "official_angular_velocities_sha256": hashlib.sha256(
                np.asarray(sample_value["instances"]["angular_velocities"]).tobytes()
            ).hexdigest(),
            "renderer": "task221-velocity-overlay-v1.4.0",
            "source_quality_filter": quality,
            "annotation_eligibility_source": "official_per_frame_segmentation_pixel_count",
            "visibility_threshold_source_pixels": VISIBILITY_THRESHOLD,
            "marker_edge_margin_source_pixels": MARKER_EDGE_MARGIN_SOURCE_PIXELS,
            "label_leader_width_output_pixels": LABEL_LEADER_WIDTH_OUTPUT_PIXELS,
            "diagnostics": diagnostics,
        }
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": "Google Research Kubric MOVi",
            "split": ref.split,
            "sample_id": f"{ref.variant}/128x128/1.0.0/{ref.split}/{ref.split_index:05d}/{video_name}",
            "uri": f"{RAW_PREFIX}/tfds/{ref.variant}/128x128/1.0.0/",
        }
        pipeline = {
            "name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit,
        }
        destination = output_root / sample_id
        if destination.exists():
            status, validated_destination = write_sample(
                TaskSample(
                    sample_id=sample_id, input_video=Path("unused-input"),
                    target_video=Path("unused-target"), prompt=PROMPT,
                    task=task, source=source, pipeline=pipeline, optional=optional,
                ),
                output_root,
            )
            validate_sample(validated_destination, commit)
            if status != "skipped":
                raise ValueError("existing sample was not safely skipped")
            skipped += 1
            continue
        with tempfile.TemporaryDirectory(prefix="task221-") as temporary_name:
            temporary = Path(temporary_name)
            encode_video(input_frames, temporary / "input_video.mp4")
            encode_video(target_frames, temporary / "target_video.mp4")
            task_sample = TaskSample(
                sample_id=sample_id,
                input_video=temporary / "input_video.mp4",
                target_video=temporary / "target_video.mp4",
                prompt=PROMPT,
                task=task,
                source=source,
                pipeline=pipeline,
                optional=optional,
            )
            status, destination = write_sample(task_sample, output_root)
            validate_sample(destination, commit)
            if status == "written":
                written += 1
            else:
                skipped += 1
    if seen != set(selected_list):
        raise ValueError(f"selected candidates missing: {sorted(set(selected_list) - seen)}")
    return {
        "candidate_count": len(inventory),
        "selected_ordinals": selected_list,
        "selected_count": len(selected_list),
        "written": written,
        "skipped": skipped,
        "raw_audit": raw_audit,
    }
