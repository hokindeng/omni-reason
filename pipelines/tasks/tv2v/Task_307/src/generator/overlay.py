"""Deterministic point, trail, and occlusion-marker compositing."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from . import config
from .models import PointTrack, SceneBundle


def raster_center(position_xy: tuple[float, float]) -> tuple[int, int]:
    """Use one documented half-up float-to-pixel rule for every marker."""
    return tuple(int(math.floor(value + 0.5)) for value in position_xy)  # type: ignore[return-value]


def _ellipse_box(center: tuple[int, int], radius: int) -> tuple[int, int, int, int]:
    x, y = center
    return x - radius, y - radius, x + radius, y + radius


def _draw_solid(
    draw: ImageDraw.ImageDraw, center: tuple[int, int], color: tuple[int, int, int, int]
) -> None:
    draw.ellipse(_ellipse_box(center, config.DOT_RADIUS), fill=color)


def _draw_hollow(
    draw: ImageDraw.ImageDraw, center: tuple[int, int], color: tuple[int, int, int, int]
) -> None:
    draw.ellipse(
        _ellipse_box(center, config.HOLLOW_RADIUS),
        outline=color,
        width=config.HOLLOW_STROKE,
    )


def _draw_trail(
    draw: ImageDraw.ImageDraw,
    track: PointTrack,
    frame_index: int,
    color: tuple[int, int, int],
) -> None:
    start = max(0, frame_index - config.TRAIL_LENGTH + 1)
    for history_index in range(start, frame_index):
        if track.occluded[history_index]:
            continue
        age = frame_index - history_index
        alpha = max(24, 176 - age * 24)
        draw.ellipse(
            _ellipse_box(
                raster_center(track.positions_xy[history_index]), config.TRAIL_RADIUS
            ),
            fill=(*color, alpha),
        )


def render_frame(
    clean_frame: Image.Image,
    tracks: Iterable[PointTrack],
    frame_index: int,
    *,
    role: str,
) -> Image.Image:
    if role not in {"input", "target"}:
        raise ValueError("role must be input or target")
    base = clean_frame.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    ordered_tracks = tuple(tracks)
    if role == "input":
        for track in ordered_tracks:
            if frame_index < config.QUERY_FRAMES:
                color = config.POINT_COLORS[track.point_id]
                center = raster_center(track.positions_xy[frame_index])
                _draw_solid(draw, center, (*color, 255))
        return Image.alpha_composite(base, overlay).convert("RGB")

    # Trails are background context. Draw every trail before any current marker so
    # a later point's history can never cover an earlier point's identity marker.
    for track in ordered_tracks:
        if not track.occluded[frame_index]:
            _draw_trail(
                draw,
                track,
                frame_index,
                config.POINT_COLORS[track.point_id],
            )
    for track in ordered_tracks:
        color = config.POINT_COLORS[track.point_id]
        center = raster_center(track.positions_xy[frame_index])
        if track.occluded[frame_index]:
            _draw_hollow(draw, center, (*color, 255))
        else:
            _draw_solid(draw, center, (*color, 255))
    return Image.alpha_composite(base, overlay).convert("RGB")


def render_overlay_sequences(
    bundle: SceneBundle, input_root: Path, target_root: Path
) -> dict[str, object]:
    input_root.mkdir(parents=True, exist_ok=False)
    target_root.mkdir(parents=True, exist_ok=False)
    drawing_records: list[dict[str, object]] = []
    for frame_index in range(config.NUM_FRAMES):
        with Image.open(bundle.frame_path(frame_index)) as frame:
            clean = frame.convert("RGB")
        if clean.size != (config.WIDTH, config.HEIGHT):
            raise ValueError(
                "Kubric RGB frame geometry does not match the frozen configuration"
            )
        input_frame = render_frame(clean, bundle.tracks, frame_index, role="input")
        target_frame = render_frame(clean, bundle.tracks, frame_index, role="target")
        input_frame.save(input_root / f"frame_{frame_index:05d}.png", compress_level=9)
        target_frame.save(
            target_root / f"frame_{frame_index:05d}.png", compress_level=9
        )
        drawing_records.append(
            {
                "frame_index": frame_index,
                "centers_xy": [
                    list(raster_center(track.positions_xy[frame_index]))
                    for track in bundle.tracks
                ],
                "occluded": [track.occluded[frame_index] for track in bundle.tracks],
            }
        )
    return {
        "coordinate_rule": "tapvid-half-up-canonical-output-pixel-centers",
        "input_query_frame_range": [0, config.QUERY_FRAMES - 1],
        "drawing_records": drawing_records,
    }


def verify_overlay_sequences(
    bundle: SceneBundle,
    input_root: Path,
    target_root: Path,
    render_result: dict[str, object],
) -> dict[str, object]:
    """Independently reconstruct every pre-encode frame and bind it to exact GT centers."""
    records = render_result.get("drawing_records")
    if not isinstance(records, list) or len(records) != config.NUM_FRAMES:
        raise ValueError("overlay renderer did not emit one drawing record per frame")
    frame_hashes: list[dict[str, str]] = []
    strict_center_checks = 0
    for frame_index, record in enumerate(records):
        expected_centers = [
            list(raster_center(track.positions_xy[frame_index]))
            for track in bundle.tracks
        ]
        expected_occluded = [track.occluded[frame_index] for track in bundle.tracks]
        if record != {
            "frame_index": frame_index,
            "centers_xy": expected_centers,
            "occluded": expected_occluded,
        }:
            raise ValueError(
                f"frame {frame_index}: overlay draw record does not equal GT"
            )
        strict_center_checks += len(expected_centers)
        with Image.open(bundle.frame_path(frame_index)) as image:
            clean = image.convert("RGB")
        role_hashes: dict[str, str] = {}
        for role, root in (("input", input_root), ("target", target_root)):
            with Image.open(root / f"frame_{frame_index:05d}.png") as image:
                observed = image.convert("RGB")
            expected = render_frame(clean, bundle.tracks, frame_index, role=role)
            if observed.tobytes() != expected.tobytes():
                raise ValueError(
                    f"frame {frame_index}: {role} overlay differs from GT reconstruction"
                )
            role_hashes[role] = hashlib.sha256(observed.tobytes()).hexdigest()
        role_hashes["clean"] = hashlib.sha256(clean.tobytes()).hexdigest()
        frame_hashes.append(role_hashes)
    return {
        "schema": "task307-preencode-overlay-audit/1",
        "status": "PASS",
        "coordinate_rule": render_result["coordinate_rule"],
        "frame_count": config.NUM_FRAMES,
        "point_count": config.NUM_QUERY_POINTS,
        "strict_gt_center_checks": strict_center_checks,
        "drawing_records": records,
        "rgb_frame_hashes_sha256": hashlib.sha256(
            json.dumps(frame_hashes, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
    }
