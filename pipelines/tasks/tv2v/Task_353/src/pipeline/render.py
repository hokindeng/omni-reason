"""Derive trigger events and render deterministic overlay frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import RenderConfig
from .physion import Trial


@dataclass(frozen=True)
class TriggerEvent:
    object_id: int
    frame_index: int
    rank: int
    angle_degrees: float
    angular_speed_rad_s: float


def _quaternion_angles_degrees(rotations: np.ndarray) -> np.ndarray:
    initial = rotations[0]
    initial_norm = np.linalg.norm(initial)
    current_norm = np.linalg.norm(rotations, axis=1)
    if initial_norm <= 0 or np.any(current_norm <= 0):
        raise ValueError("zero-norm quaternion")
    dots = np.abs(np.sum(rotations * initial[None, :], axis=1) / (current_norm * initial_norm))
    return np.degrees(2.0 * np.arccos(np.clip(dots, -1.0, 1.0)))


def derive_trigger_events(trial: Trial, config: RenderConfig) -> list[TriggerEvent]:
    object_index = {int(object_id): index for index, object_id in enumerate(trial.object_ids)}
    pending: list[tuple[int, int, float, float]] = []
    for object_id in trial.chain_object_ids:
        index = object_index[object_id]
        angles = _quaternion_angles_degrees(trial.rotations[:, index, :])
        speeds = np.linalg.norm(trial.angular_velocities[:, index, :], axis=1)
        active = (angles >= config.tilt_threshold_degrees) | (
            speeds >= config.angular_speed_threshold_rad_s
        )
        trigger: int | None = None
        for frame_index in range(0, len(active) - config.persistence_frames + 1):
            if bool(np.all(active[frame_index : frame_index + config.persistence_frames])):
                trigger = frame_index
                break
        if trigger is not None:
            pending.append((object_id, trigger, float(angles[trigger]), float(speeds[trigger])))
    if len(pending) < 2:
        raise ValueError("trial has fewer than two triggered chain objects")
    frame_to_rank = {
        frame_index: rank
        for rank, frame_index in enumerate(sorted({item[1] for item in pending}), start=1)
    }
    return [
        TriggerEvent(
            object_id=object_id,
            frame_index=frame_index,
            rank=frame_to_rank[frame_index],
            angle_degrees=angle,
            angular_speed_rad_s=speed,
        )
        for object_id, frame_index, angle, speed in sorted(pending, key=lambda item: (item[1], item[0]))
    ]


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _mask_centroid(mask: np.ndarray) -> tuple[int, int] | None:
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    return int(np.median(cols)), int(np.median(rows))


def _nearest_centroids(masks: list[np.ndarray]) -> list[tuple[int, int]]:
    observed = [_mask_centroid(mask) for mask in masks]
    if not any(item is not None for item in observed):
        raise ValueError("participating object is never visible in official segmentation")
    result: list[tuple[int, int]] = []
    visible_indices = [index for index, value in enumerate(observed) if value is not None]
    for index, value in enumerate(observed):
        if value is not None:
            result.append(value)
            continue
        nearest = min(visible_indices, key=lambda candidate: (abs(candidate - index), candidate))
        result.append(observed[nearest])  # type: ignore[arg-type]
    return result


def render_target_frames(
    trial: Trial, events: list[TriggerEvent], config: RenderConfig
) -> list[np.ndarray]:
    object_index = {int(object_id): index for index, object_id in enumerate(trial.object_ids)}
    masks_by_object: dict[int, list[np.ndarray]] = {}
    centroids_by_object: dict[int, list[tuple[int, int]]] = {}
    for event in events:
        color = trial.segmentation_colors[object_index[event.object_id]]
        masks = [np.all(frame == color[None, None, :], axis=2) for frame in trial.id_frames]
        masks_by_object[event.object_id] = masks
        centroids_by_object[event.object_id] = _nearest_centroids(masks)

    rendered: list[np.ndarray] = []
    badge_radius = max(9, round(min(trial.rgb_frames[0].shape[:2]) * 0.04))
    font = _font(max(11, badge_radius + 2))
    for frame_index, source in enumerate(trial.rgb_frames):
        frame = source.astype(np.float32).copy()
        for event in events:
            if event.frame_index <= frame_index < event.frame_index + config.highlight_frames:
                mask = masks_by_object[event.object_id][frame_index]
                frame[mask] = (
                    frame[mask] * (1.0 - config.highlight_alpha)
                    + np.array([255.0, 220.0, 0.0]) * config.highlight_alpha
                )
        image = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for event in events:
            if frame_index < event.frame_index:
                continue
            x, y = centroids_by_object[event.object_id][frame_index]
            x = min(max(x, badge_radius), image.width - badge_radius - 1)
            y = min(max(y, badge_radius), image.height - badge_radius - 1)
            draw.ellipse(
                (x - badge_radius, y - badge_radius, x + badge_radius, y + badge_radius),
                fill=(20, 20, 20),
                outline=(255, 255, 255),
                width=2,
            )
            text = str(event.rank)
            bounds = draw.textbbox((0, 0), text, font=font)
            draw.text(
                (x - (bounds[2] - bounds[0]) / 2, y - (bounds[3] - bounds[1]) / 2 - 1),
                text,
                font=font,
                fill=(255, 255, 255),
            )
        rendered.append(np.asarray(image, dtype=np.uint8))
    return rendered
