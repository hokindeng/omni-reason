"""Deterministic pixel overlays for modal masks, contacts, and current state."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(mask.astype(bool), radius)
    result = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result |= padded[dy:dy + height, dx:dx + width]
    return result


def outline(mask: np.ndarray, radius: int = config.OUTLINE_RADIUS_PX) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("instance mask must be HxW")
    return _dilate(mask, radius) & ~mask.astype(bool)


def _paint_mask(frame: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int]) -> None:
    alpha = config.MASK_ALPHA
    frame[mask] = np.rint(
        frame[mask].astype(np.float32) * (1.0 - alpha)
        + np.asarray(rgb, dtype=np.float32) * alpha
    ).astype(np.uint8)


def _paint_disk(
    frame: np.ndarray,
    x: float,
    y: float,
    radius: int,
    rgb: tuple[int, int, int],
) -> None:
    height, width = frame.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    yy, xx = np.ogrid[:height, :width]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    frame[disk] = rgb


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _paint_state_bar(
    frame: np.ndarray,
    *,
    state_phase_index: int,
    frame_index: int,
    frame_count: int,
) -> np.ndarray:
    """Append one compact, non-occluding task-stage bar below the source view."""
    if state_phase_index not in range(len(config.STATE_PHASE_LABELS)):
        raise ValueError("state phase index is outside the frozen phase inventory")
    if frame_count <= 0 or frame_index not in range(frame_count):
        raise ValueError("frame index/count differ from the state bar timeline")
    height, width = frame.shape[:2]
    if width < 480:
        raise ValueError("state bar requires a source frame width of at least 480 pixels")
    bar_height = config.STATE_BAR_HEIGHT_PX
    canvas = np.full(
        (height + bar_height, width, 3),
        config.STATE_BAR_BACKGROUND_RGB,
        dtype=np.uint8,
    )
    canvas[:height] = frame
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    bar_top = height
    active_label = config.STATE_PHASE_LABELS[state_phase_index]

    draw.line(
        (0, bar_top, width, bar_top),
        fill=config.STATE_BAR_ACTIVE_RGB,
        width=2,
    )
    draw.text(
        (14, bar_top + 8),
        "CURRENT PHASE",
        font=_font(10),
        fill=config.STATE_BAR_MUTED_RGB,
    )
    draw.text(
        (112, bar_top + 6),
        active_label,
        font=_font(15),
        fill=config.STATE_BAR_TEXT_RGB,
    )

    gap = 6
    margin = 12
    segment_top = bar_top + 38
    segment_bottom = height + bar_height - 10
    segment_width = (width - 2 * margin - 3 * gap) / 4
    for index, label in enumerate(config.STATE_PHASE_LABELS):
        left = margin + index * (segment_width + gap)
        right = left + segment_width
        active = index == state_phase_index
        draw.rounded_rectangle(
            (left, segment_top, right, segment_bottom),
            radius=7,
            fill=(
                config.STATE_BAR_CARD_RGB
                if active
                else config.STATE_BAR_BACKGROUND_RGB
            ),
            outline=(
                config.STATE_BAR_ACTIVE_RGB
                if active
                else config.STATE_BAR_LINE_RGB
            ),
            width=2 if active else 1,
        )
        draw.text(
            (left + 7, segment_top + 5),
            f"{index + 1:02d}",
            font=_font(8),
            fill=(
                config.STATE_BAR_ACTIVE_RGB
                if active
                else config.STATE_BAR_MUTED_RGB
            ),
        )
        label_font = _font(8 if len(label) > 16 else 9)
        bounds = draw.textbbox((0, 0), label, font=label_font)
        text_width = bounds[2] - bounds[0]
        draw.text(
            (left + (segment_width - text_width) / 2, segment_top + 23),
            label,
            font=label_font,
            fill=(
                config.STATE_BAR_TEXT_RGB
                if active
                else config.STATE_BAR_MUTED_RGB
            ),
        )
    return np.asarray(image, dtype=np.uint8)


def render_overlay(
    rgb: np.ndarray,
    role_masks: Mapping[str, np.ndarray],
    *,
    roles: Sequence[str],
    contact_points_xy: Sequence[tuple[float, float]],
    state_phase_index: int,
    frame_index: int,
    frame_count: int,
    grasped_roles: Sequence[str] = (),
    engaged_roles: Sequence[str] = (),
) -> np.ndarray:
    frame = np.asarray(rgb).copy()
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("RGB frame must be uint8 HxWx3")
    if set(role_masks) != set(roles):
        raise ValueError("role mask inventory differs from frozen roles")
    for role in roles:
        mask = np.asarray(role_masks[role], dtype=bool)
        if mask.shape != frame.shape[:2] or not np.any(mask):
            raise ValueError(f"role mask is empty or mis-shaped: {role}")
        _paint_mask(frame, mask, config.ROLE_COLORS[role])
    for role in grasped_roles:
        frame[outline(np.asarray(role_masks[role], dtype=bool))] = config.GRASP_RGB
    for role in engaged_roles:
        frame[outline(np.asarray(role_masks[role], dtype=bool))] = config.ENGAGED_RGB
    for x, y in contact_points_xy:
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("contact point must be finite")
        _paint_disk(frame, x, y, config.CONTACT_RADIUS_PX, config.CONTACT_RGB)
    return _paint_state_bar(
        frame,
        state_phase_index=state_phase_index,
        frame_index=frame_index,
        frame_count=frame_count,
    )
