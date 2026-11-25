"""Frozen visible-state and raster contract for Task 433.

Raw SoccerNet ``track_id`` values are accepted only as private join keys.  The
public frame specifications and rendered pixels produced here are invariant to
any one-to-one renaming of those source keys.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from .config import (
    BITMAP_FONT_SCALE,
    CANVAS_BACKGROUND_RGB,
    DISPLAY_ID_MAX,
    JERSEY_TAG_BACKGROUND_RGB,
    JERSEY_TAG_TEXT_RGB,
    MARKER_OUTLINE_PX,
    MARKER_OUTLINE_RGB,
    MARKER_RADIUS_PX,
    MARKER_TEXT_RGB,
    PITCH_FILL_RGB,
    PITCH_LINE_RGB,
    PITCH_METERS,
    PITCH_PIXELS_PER_METER,
    PITCH_RECT_XYXY,
    ROLE_ORDER,
    TEAM_FILL_RGB,
    TEAM_ORDER,
    VIDEO_SIZE,
)


class RenderContractError(ValueError):
    """A source state cannot be represented by the frozen visible contract."""


class AmbiguousDisplayIdentity(RenderContractError):
    """Two trajectories have the same complete observable birth key."""


class LabelLayoutError(RenderContractError):
    """An annotated jersey tag has no collision-free deterministic placement."""


ROLE_RANK = {value: index for index, value in enumerate(ROLE_ORDER)}
TEAM_RANK = {value: index for index, value in enumerate(TEAM_ORDER)}
ROLE_SHAPE = {
    "player": "circle",
    "goalkeeper": "circle",
    "referee": "circle",
    "other": "circle",
}

# Platform-independent 3x5 bitmap glyphs.  No host font discovery is allowed.
FONT_3X5: dict[str, tuple[str, ...]] = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    "J": ("001", "001", "001", "101", "111"),
}

# Jersey tags try these positions in this exact order.  The fallback is failure,
# never omission or silent overlap.
TAG_OFFSET_ORDER = ("north", "east", "south", "west", "northeast", "southeast", "southwest", "northwest")
PITCH_LINE_WIDTH_PX = 3
CENTRE_CIRCLE_RADIUS_PX = 128
CENTRE_SPOT_RADIUS_PX = 3
TAG_MARKER_GAP_PX = 3
TAG_PADDING_X_PX = 3
TAG_PADDING_Y_PX = 2
TAG_BORDER_PX = 1
PITCH_HALF_EXTENTS_METRES = (PITCH_METERS[0] / 2.0, PITCH_METERS[1] / 2.0)


@dataclass(frozen=True)
class CanonicalWindow:
    display_by_source_track: Mapping[str, int]
    public_frames: tuple[tuple[dict[str, Any], ...], ...]
    visible_state_sha256: str


def normalize_jersey(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RenderContractError(f"invalid jersey value: {value!r}")
    text = str(value).strip()
    if not text:
        return None
    if not re.fullmatch(r"\d{1,2}", text):
        raise RenderContractError(f"jersey must be an integer from 0 through 99: {value!r}")
    number = int(text)
    if not 0 <= number <= 99:
        raise RenderContractError(f"jersey outside 0 through 99: {value!r}")
    return str(number)


def project_pitch_coordinate(x_metres: float, y_metres: float) -> tuple[int, int]:
    """Project one metric point and fail if a complete marker would be clipped."""

    if not math.isfinite(x_metres) or not math.isfinite(y_metres):
        raise RenderContractError("pitch coordinates must be finite")
    left, top, _, _ = PITCH_RECT_XYXY
    half_width, half_height = PITCH_HALF_EXTENTS_METRES
    x_float = left + PITCH_PIXELS_PER_METER * (x_metres + half_width)
    y_float = top + PITCH_PIXELS_PER_METER * (y_metres + half_height)
    # Explicit half-up rounding; Python's round-to-even is not part of the task.
    x_pixel = math.floor(x_float + 0.5)
    y_pixel = math.floor(y_float + 0.5)
    width, height = VIDEO_SIZE
    if not (
        MARKER_RADIUS_PX <= x_pixel < width - MARKER_RADIUS_PX
        and MARKER_RADIUS_PX <= y_pixel < height - MARKER_RADIUS_PX
    ):
        raise RenderContractError(
            "bbox_pitch projects outside the marker-safe canvas: "
            f"({x_metres}, {y_metres}) -> ({x_pixel}, {y_pixel})"
        )
    return x_pixel, y_pixel


def _birth_key(frame_index: int, row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        frame_index,
        int(row["pixel_y"]),
        int(row["pixel_x"]),
        ROLE_RANK[row["role"]],
        TEAM_RANK[row.get("team")],
    )


def _text_size(text: str, scale: int = BITMAP_FONT_SCALE) -> tuple[int, int]:
    if not text or any(character not in FONT_3X5 for character in text):
        raise RenderContractError(f"unsupported bitmap text: {text!r}")
    return ((3 * len(text) + len(text) - 1) * scale, 5 * scale)


def _rectangles_overlap(left: Sequence[int], right: Sequence[int]) -> bool:
    return not (left[2] < right[0] or right[2] < left[0] or left[3] < right[1] or right[3] < left[1])


def _tag_candidates(cx: int, cy: int, width: int, height: int) -> tuple[tuple[int, int, int, int], ...]:
    gap = MARKER_RADIUS_PX + TAG_MARKER_GAP_PX
    half_width = width // 2
    half_height = height // 2
    anchors = (
        (cx, cy - gap - half_height),
        (cx + gap + half_width, cy),
        (cx, cy + gap + half_height),
        (cx - gap - half_width, cy),
        (cx + gap + half_width, cy - gap - half_height),
        (cx + gap + half_width, cy + gap + half_height),
        (cx - gap - half_width, cy + gap + half_height),
        (cx - gap - half_width, cy - gap - half_height),
    )
    return tuple(
        (
            anchor_x - half_width,
            anchor_y - half_height,
            anchor_x - half_width + width - 1,
            anchor_y - half_height + height - 1,
        )
        for anchor_x, anchor_y in anchors
    )


def layout_frame(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Render identity markers only; jersey attributes have no visual effect."""

    ordered = sorted(rows, key=lambda row: (int(row["pixel_y"]), int(row["pixel_x"]), TEAM_RANK[row.get("team")], ROLE_RANK[row["role"]]))
    visible: list[dict[str, Any]] = []
    width, height = VIDEO_SIZE
    for z_order, row in enumerate(ordered):
        display_id = int(row["display_id"])
        if not 1 <= display_id <= DISPLAY_ID_MAX:
            raise RenderContractError(f"display ID outside 1..{DISPLAY_ID_MAX}: {display_id}")
        role = row["role"]
        team = row.get("team")
        if role not in ROLE_SHAPE or team not in TEAM_FILL_RGB:
            raise RenderContractError("unknown role or team in visible row")
        visible.append(
            {
                "display_id": display_id,
                "pixel_x": int(row["pixel_x"]),
                "pixel_y": int(row["pixel_y"]),
                "role": role,
                "role_shape": ROLE_SHAPE[role],
                "team": team,
                "fill_rgb": list(TEAM_FILL_RGB[team]),
                "jersey": None,
                "jersey_box_xyxy": None,
                "z_order": z_order,
            }
        )
    return tuple(visible)


def canonicalize_window(
    by_frame: Mapping[int, Sequence[Mapping[str, Any]]],
    start_frame: int,
    end_frame_exclusive: int,
) -> CanonicalWindow:
    """Replace raw IDs with observable per-window display IDs.

    A raw ID is used only to join rows belonging to the same official
    trajectory.  Sorting and every public field exclude it.
    """

    trajectories: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for frame_index in range(start_frame, end_frame_exclusive):
        for row in by_frame.get(frame_index, ()):
            trajectories[str(row["track_id"])].append((frame_index, row))
    if len(trajectories) > DISPLAY_ID_MAX:
        raise RenderContractError(f"window has more than {DISPLAY_ID_MAX} trajectories")

    keyed: list[tuple[tuple[Any, ...], str]] = []
    for source_track, observations in trajectories.items():
        observations.sort(key=lambda item: item[0])
        first_frame, first_row = observations[0]
        keyed.append((_birth_key(first_frame - start_frame, first_row), source_track))
    keyed.sort(key=lambda item: item[0])
    for previous, current in zip(keyed, keyed[1:]):
        if previous[0] == current[0]:
            raise AmbiguousDisplayIdentity(
                "two source trajectories have the same observable first-appearance key"
            )

    display_by_source = {
        source_track: index for index, (_, source_track) in enumerate(keyed, start=1)
    }
    public_frames: list[tuple[dict[str, Any], ...]] = []
    for frame_index in range(start_frame, end_frame_exclusive):
        public_rows = [
            {
                "display_id": display_by_source[str(row["track_id"])],
                "pixel_x": int(row["pixel_x"]),
                "pixel_y": int(row["pixel_y"]),
                "role": row["role"],
                "team": row.get("team"),
                "jersey": None,
            }
            for row in by_frame.get(frame_index, ())
        ]
        public_frames.append(layout_frame(public_rows))
    encoded = json.dumps(public_frames, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return CanonicalWindow(
        display_by_source_track=display_by_source,
        public_frames=tuple(public_frames),
        visible_state_sha256=hashlib.sha256(encoded).hexdigest(),
    )


def _draw_bitmap_text(
    image: Image.Image,
    xy: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
    *,
    scale: int = BITMAP_FONT_SCALE,
) -> None:
    pixels = image.load()
    origin_x, origin_y = xy
    for character_index, character in enumerate(text):
        glyph = FONT_3X5[character]
        glyph_x = origin_x + character_index * 4 * scale
        for row_index, row in enumerate(glyph):
            for column_index, bit in enumerate(row):
                if bit == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            pixels[glyph_x + column_index * scale + dx, origin_y + row_index * scale + dy] = color


def _draw_marker(draw: ImageDraw.ImageDraw, row: Mapping[str, Any]) -> None:
    cx, cy = int(row["pixel_x"]), int(row["pixel_y"])
    radius = MARKER_RADIUS_PX
    bounds = (cx - radius, cy - radius, cx + radius, cy + radius)
    fill = tuple(row["fill_rgb"])
    shape = row["role_shape"]
    if shape == "circle":
        draw.ellipse(bounds, fill=fill, outline=MARKER_OUTLINE_RGB, width=MARKER_OUTLINE_PX)
    elif shape == "diamond":
        draw.polygon(
            ((cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy)),
            fill=fill,
            outline=MARKER_OUTLINE_RGB,
            width=MARKER_OUTLINE_PX,
        )
    elif shape == "square":
        draw.rectangle(bounds, fill=fill, outline=MARKER_OUTLINE_RGB, width=MARKER_OUTLINE_PX)
    elif shape == "triangle":
        draw.polygon(
            ((cx, cy - radius), (cx + radius, cy + radius), (cx - radius, cy + radius)),
            fill=fill,
            outline=MARKER_OUTLINE_RGB,
            width=MARKER_OUTLINE_PX,
        )
    else:  # guarded by layout_frame; retained as a fail-closed renderer assertion.
        raise RenderContractError(f"unknown marker shape: {shape}")


def render_target_frame(rows: Sequence[Mapping[str, Any]]) -> Image.Image:
    """Reference rasterizer for golden-contract tests and the future renderer."""

    visible = layout_frame(rows)
    image = Image.new("RGB", VIDEO_SIZE, CANVAS_BACKGROUND_RGB)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = PITCH_RECT_XYXY
    draw.rectangle(
        (left, top, right, bottom),
        fill=PITCH_FILL_RGB,
        outline=PITCH_LINE_RGB,
        width=PITCH_LINE_WIDTH_PX,
    )
    centre_x = (left + right) // 2
    centre_y = (top + bottom) // 2
    draw.line(
        (centre_x, top, centre_x, bottom),
        fill=PITCH_LINE_RGB,
        width=PITCH_LINE_WIDTH_PX,
    )
    centre_radius = CENTRE_CIRCLE_RADIUS_PX  # round(9.15 metres * 14 pixels/metre)
    draw.ellipse(
        (centre_x - centre_radius, centre_y - centre_radius, centre_x + centre_radius, centre_y + centre_radius),
        outline=PITCH_LINE_RGB,
        width=PITCH_LINE_WIDTH_PX,
    )
    draw.ellipse(
        (
            centre_x - CENTRE_SPOT_RADIUS_PX,
            centre_y - CENTRE_SPOT_RADIUS_PX,
            centre_x + CENTRE_SPOT_RADIUS_PX,
            centre_y + CENTRE_SPOT_RADIUS_PX,
        ),
        fill=PITCH_LINE_RGB,
    )

    # Render only team-position circles. Internal tracking IDs never draw text.
    for row in visible:
        _draw_marker(draw, row)

    return image


def render_contract_payload() -> dict[str, Any]:
    """Machine-readable complete visible contract, suitable for hashing."""

    return {
        "version": "task433-visible-contract/4",
        "video_size": list(VIDEO_SIZE),
        "pitch_rect_xyxy": list(PITCH_RECT_XYXY),
        "pitch_extent_metres": list(PITCH_METERS),
        "pitch_pixels_per_meter": PITCH_PIXELS_PER_METER,
        "projection": {
            "input_units": "metres",
            "input_axes": {"x": "touchline-length", "y": "goal-line-width"},
            "metric_origin_xy": [
                -PITCH_HALF_EXTENTS_METRES[0],
                -PITCH_HALF_EXTENTS_METRES[1],
            ],
            "pixel_origin_xy": [PITCH_RECT_XYXY[0], PITCH_RECT_XYXY[1]],
            "formula": {
                "pixel_x": "floor(left + pixels_per_metre * (x - metric_origin_x) + 0.5)",
                "pixel_y": "floor(top + pixels_per_metre * (y - metric_origin_y) + 0.5)",
            },
            "rounding": "half-up-via-floor(value+0.5)",
            "coordinate_clamping": False,
            "marker_safe_canvas_centres": {
                "predicate": "radius <= centre < canvas_extent - radius",
                "x_min_inclusive": MARKER_RADIUS_PX,
                "x_max_inclusive": VIDEO_SIZE[0] - MARKER_RADIUS_PX - 1,
                "y_min_inclusive": MARKER_RADIUS_PX,
                "y_max_inclusive": VIDEO_SIZE[1] - MARKER_RADIUS_PX - 1,
                "failure": "reject-source-row",
            },
        },
        "pitch_geometry": {
            "line_width_px": PITCH_LINE_WIDTH_PX,
            "halfway_line": "vertical-through-pitch-centre",
            "centre_circle_radius_px": CENTRE_CIRCLE_RADIUS_PX,
            "centre_spot_radius_px": CENTRE_SPOT_RADIUS_PX,
        },
        "marker_radius_px": MARKER_RADIUS_PX,
        "marker_outline_px": MARKER_OUTLINE_PX,
        "role_order": list(ROLE_ORDER),
        "role_shape": ROLE_SHAPE,
        "team_order": list(TEAM_ORDER),
        "team_fill_rgb": {
            "left": list(TEAM_FILL_RGB["left"]),
            "right": list(TEAM_FILL_RGB["right"]),
            "none": list(TEAM_FILL_RGB[None]),
        },
        "colors": {
            "canvas": list(CANVAS_BACKGROUND_RGB),
            "pitch": list(PITCH_FILL_RGB),
            "pitch_line": list(PITCH_LINE_RGB),
            "marker_outline": list(MARKER_OUTLINE_RGB),
        },
        "text_output": "none; no numbers, names, IDs or labels",
        "internal_identity": "first-frame, pixel-y, pixel-x, role-rank, team-rank; never rendered or a model output requirement",
        "marker_z_order": "pixel-y, pixel-x, team-rank, role-rank; independent-of-tracking-ID",
        "jersey_output": "disabled-by-owner; no tags, ordering or scoring",
        "observable-key-tie": "exclude-window",
    }


def render_contract_sha256() -> str:
    encoded = json.dumps(render_contract_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
