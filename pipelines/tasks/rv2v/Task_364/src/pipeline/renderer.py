"""Deterministic query-marker Reference and causal Target rendering."""

from __future__ import annotations

import colorsys
import hashlib
import io
from collections.abc import Mapping

from PIL import Image, ImageDraw

from .config import QUERY_MARKER_RADIUS, TRAIL_PREVIOUS_FRAMES
from .source import Annotation


def decode_frame(
    data: bytes,
    *,
    identity: str,
    expected_size: tuple[int, int],
) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.size != expected_size:
                raise ValueError(
                    f"unexpected frame geometry {image.size}, expected {expected_size}"
                )
            return image.convert("RGB")
    except Exception as error:
        raise ValueError(f"unreadable source frame: {identity}") from error


def track_color(sequence_id: str, track_id: int) -> tuple[int, int, int]:
    """Return one stable bright color for a sequence-local identity."""
    seed = int.from_bytes(hashlib.sha256(sequence_id.encode()).digest()[:8], "big")
    phase = (seed / (1 << 64) + track_id * 0.618033988749895) % 1.0
    return tuple(
        round(channel * 255)
        for channel in colorsys.hsv_to_rgb(phase, 0.82, 0.98)
    )


def _clipped_center(
    row: Annotation, frame_size: tuple[int, int]
) -> tuple[int, int]:
    width, height = frame_size
    x, y = row.center
    return (
        min(width - 1, max(0, round(x))),
        min(height - 1, max(0, round(y))),
    )


def _clipped_box(
    row: Annotation, frame_size: tuple[int, int]
) -> tuple[int, int, int, int]:
    # UAVDT boxes are 1-based [left, top, width, height].
    width, height = frame_size
    left = min(width - 1, max(0, row.left - 1))
    top = min(height - 1, max(0, row.top - 1))
    right = min(width - 1, max(0, row.left + row.width - 2))
    bottom = min(height - 1, max(0, row.top + row.height - 2))
    if right < left or bottom < top:
        raise ValueError(f"box has no visible pixels: frame={row.frame}, track={row.track_id}")
    return left, top, right, bottom


def _causal_points(
    row: Annotation,
    frame_rows: Mapping[int, Mapping[int, Annotation]],
    clip_start: int,
    frame_size: tuple[int, int],
) -> list[tuple[int, int]]:
    newest_first = [_clipped_center(row, frame_size)]
    oldest_allowed = max(clip_start, row.frame - TRAIL_PREVIOUS_FRAMES)
    for previous_frame in range(row.frame - 1, oldest_allowed - 1, -1):
        previous = frame_rows.get(previous_frame, {}).get(row.track_id)
        if previous is None:
            break
        newest_first.append(_clipped_center(previous, frame_size))
    return list(reversed(newest_first))


def first_observation_frames(
    frame_rows: Mapping[int, Mapping[int, Annotation]],
) -> dict[int, int]:
    """Return each requested track's first annotated frame in this clip."""
    result: dict[int, int] = {}
    for frame_number in sorted(frame_rows):
        for track_id in frame_rows[frame_number]:
            result.setdefault(track_id, frame_number)
    return result


def render_query_reference(
    frame: Image.Image,
    *,
    sequence_id: str,
    frame_number: int,
    frame_rows: Mapping[int, Mapping[int, Annotation]],
    first_frames: Mapping[int, int],
) -> Image.Image:
    """Mark each requested vehicle once without exposing its box or later path."""
    current_rows = sorted(
        (
            row
            for row in frame_rows.get(frame_number, {}).values()
            if first_frames.get(row.track_id) == frame_number
        ),
        key=lambda row: row.track_id,
    )
    if not current_rows:
        return frame.copy()

    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    for row in current_rows:
        center_x, center_y = _clipped_center(row, frame.size)
        color = track_color(sequence_id, row.track_id)
        radius = QUERY_MARKER_RADIUS
        outer = (
            center_x - radius - 3,
            center_y - radius - 3,
            center_x + radius + 3,
            center_y + radius + 3,
        )
        inner = (
            center_x - radius,
            center_y - radius,
            center_x + radius,
            center_y + radius,
        )
        draw.ellipse(outer, outline=(0, 0, 0, 230), width=6)
        draw.ellipse(inner, outline=(*color, 255), width=4)
        draw.ellipse(
            (center_x - 2, center_y - 2, center_x + 2, center_y + 2),
            fill=(*color, 255),
        )
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def render_overlay(
    frame: Image.Image,
    *,
    sequence_id: str,
    frame_number: int,
    clip_start: int,
    frame_rows: Mapping[int, Mapping[int, Annotation]],
) -> Image.Image:
    current_rows = sorted(
        frame_rows.get(frame_number, {}).values(), key=lambda row: row.track_id
    )
    if not current_rows:
        return frame.copy()

    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    for row in current_rows:
        color = track_color(sequence_id, row.track_id)
        points = _causal_points(row, frame_rows, clip_start, frame.size)
        segment_count = len(points) - 1
        for segment_index in range(segment_count):
            age_fraction = (segment_index + 1) / max(1, segment_count)
            alpha = round(45 + 175 * age_fraction)
            draw.line(
                [points[segment_index], points[segment_index + 1]],
                fill=(*color, alpha),
                width=3,
            )

    for row in current_rows:
        color = track_color(sequence_id, row.track_id)
        draw.rectangle(_clipped_box(row, frame.size), outline=(*color, 255), width=2)
        center_x, center_y = _clipped_center(row, frame.size)
        draw.ellipse(
            (center_x - 2, center_y - 2, center_x + 2, center_y + 2),
            fill=(*color, 255),
        )
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
