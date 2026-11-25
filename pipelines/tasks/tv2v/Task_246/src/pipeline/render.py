"""Correct OpenSurfaces mesh rasterization and progressive overlay rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

from .config import (
    CAMERA_PAN_X_FRACTION,
    CAMERA_PAN_Y_FRACTION,
    CAMERA_ZOOM_END,
    CONTOUR_THICKNESS,
    FPS,
    MAX_DIMENSION,
    MIN_MASK_PIXELS,
    NUM_FRAMES,
    OVERLAY_ALPHA_END,
    OVERLAY_ALPHA_START,
    PANEL_FONT_REFERENCE_WIDTH,
    PANEL_FONT_SCALE_MAX,
    PANEL_FONT_SCALE_MIN,
)
from .source import Candidate

PALETTE_RGB = {
    "wood": (255, 166, 48),
    "metal": (57, 189, 248),
    "glass": (86, 225, 220),
    "fabric": (211, 114, 255),
    "fur": (255, 118, 168),
    "stone": (177, 189, 202),
    "foliage": (92, 220, 92),
    "food": (255, 210, 76),
}


def load_clean_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb.size
        scale = min(1.0, MAX_DIMENSION / float(max(width, height)))
        if scale < 1.0:
            rgb = rgb.resize(
                (max(2, round(width * scale)), max(2, round(height * scale))),
                Image.Resampling.LANCZOS,
            )
        array = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def rasterize_material_mask(candidate: Candidate, width: int, height: int) -> np.ndarray:
    vertices = np.asarray(candidate.vertices, dtype=np.float64).reshape(-1, 2)
    vertices[:, 0] = np.clip(np.rint(vertices[:, 0] * (width - 1)), 0, width - 1)
    vertices[:, 1] = np.clip(np.rint(vertices[:, 1] * (height - 1)), 0, height - 1)
    vertices_i32 = vertices.astype(np.int32)
    indices = np.asarray(candidate.triangles, dtype=np.int64).reshape(-1, 3)
    mask = np.zeros((height, width), dtype=np.uint8)
    # OpenSurfaces stores a triangulated surface. Fill each triangle; never draw
    # the vertex or segment arrays as one polyline (the source of the old mesh).
    for triangle in indices:
        cv2.fillConvexPoly(mask, vertices_i32[triangle], 255, lineType=cv2.LINE_8)
    if int(np.count_nonzero(mask)) < MIN_MASK_PIXELS:
        raise ValueError(f"{candidate.sample_id}: rasterized material mask is empty")
    return mask


def render_camera_motion(
    clean: np.ndarray, mask: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply one deterministic, smooth camera move to both scene and mask."""
    height, width = clean.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    # Keep edge-touching material regions in frame throughout the move.
    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        raise ValueError("cannot render camera motion for an empty mask")
    x, y, box_width, box_height = cv2.boundingRect(nonzero)
    source_corners = np.array(
        [[[x, y]], [[x + box_width - 1, y]], [[x, y + box_height - 1]], [[x + box_width - 1, y + box_height - 1]]],
        dtype=np.float32,
    )
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for frame_index in range(NUM_FRAMES):
        progress = frame_index / (NUM_FRAMES - 1)
        eased = progress * progress * (3.0 - 2.0 * progress)
        scale = 1.0 + (CAMERA_ZOOM_END - 1.0) * eased
        matrix = cv2.getRotationMatrix2D(center, 0.0, scale)
        matrix[0, 2] += width * CAMERA_PAN_X_FRACTION * np.sin(np.pi * progress)
        matrix[1, 2] += height * CAMERA_PAN_Y_FRACTION * np.sin(2.0 * np.pi * progress)
        projected = cv2.transform(source_corners, matrix).reshape(-1, 2)
        min_x, min_y = projected.min(axis=0)
        max_x, max_y = projected.max(axis=0)
        projected_center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
        projected_width = max_x - min_x
        projected_height = max_y - min_y
        target_center_x = min(max(projected_center[0], 2.0 + projected_width / 2.0), width - 3.0 - projected_width / 2.0)
        target_center_y = min(max(projected_center[1], 2.0 + projected_height / 2.0), height - 3.0 - projected_height / 2.0)
        matrix[0, 2] += target_center_x - projected_center[0]
        matrix[1, 2] += target_center_y - projected_center[1]
        frames.append(
            cv2.warpAffine(
                clean,
                matrix,
                (width, height),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        )
        masks.append(
            cv2.warpAffine(
                mask,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        )
    return frames, masks


def render_input_frames(
    clean_frames: list[np.ndarray], mask_frames: list[np.ndarray]
) -> list[np.ndarray]:
    """Show the annotated region in Input without adding material properties."""
    frames: list[np.ndarray] = []
    for clean, mask in zip(clean_frames, mask_frames, strict=True):
        frame = clean.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (80, 220, 255), 2, cv2.LINE_AA)
        frames.append(frame)
    return frames


def _reflectance_lines(candidate: Candidate) -> list[str]:
    value = candidate.reflectance
    if not value:
        return ["Reflectance: unavailable"]
    metallic = "yes" if value.get("metallic") else "no"
    color = str(value.get("color") or "unknown")
    doi = value.get("doi")
    contrast = value.get("contrast")
    return [
        f"Reflectance: measured | metallic {metallic}",
        f"Color {color} | DOI {doi} | contrast {contrast}",
    ]


def _panel_bounds(
    frame: np.ndarray, candidate: Candidate, lines: list[str]
) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    scale = _panel_font_scale(width, lines)
    text_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for line in lines)
    panel_width = min(width - 24, text_width + 28)
    panel_height = 18 + len(lines) * int(30 * scale + 9)
    anchor_x = int(candidate.label_position[0] * width)
    anchor_y = int(candidate.label_position[1] * height)
    x0 = max(12, min(width - panel_width - 12, anchor_x - panel_width // 2))
    y0 = max(12, min(height - panel_height - 12, anchor_y - panel_height // 2))
    return x0, y0, x0 + panel_width, y0 + panel_height


def _panel_font_scale(width: int, lines: list[str]) -> float:
    """Choose large, readable type without letting the longest line clip."""
    desired = max(
        PANEL_FONT_SCALE_MIN,
        min(PANEL_FONT_SCALE_MAX, width / PANEL_FONT_REFERENCE_WIDTH),
    )
    widest_at_unit_scale = max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
        for line in lines
    )
    available_text_width = width - 52  # 12 px outer margins + 14 px panel padding.
    fit_scale = available_text_width / float(widest_at_unit_scale)
    return max(0.55, min(desired, fit_scale))


def render_target_frames(
    clean_frames: list[np.ndarray], mask_frames: list[np.ndarray], candidate: Candidate
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    substance = candidate.substance.casefold()
    color_rgb = PALETTE_RGB.get(substance, (255, 196, 72))
    color_bgr = tuple(reversed(color_rgb))
    lines = [
        f"Material: {candidate.substance}",
        f"Surface: {candidate.material_name}",
        *_reflectance_lines(candidate),
    ]
    bounds = _panel_bounds(clean_frames[0], candidate, lines)
    frames: list[np.ndarray] = []
    pairs = zip(clean_frames, mask_frames, strict=True)
    for frame_index, (clean, mask) in enumerate(pairs):
        progress = (frame_index + 1) / NUM_FRAMES
        alpha = OVERLAY_ALPHA_START + (OVERLAY_ALPHA_END - OVERLAY_ALPHA_START) * progress
        frame = clean.copy()
        tint = np.empty_like(frame)
        tint[:] = color_bgr
        blended = cv2.addWeighted(frame, 1.0 - alpha, tint, alpha, 0.0)
        frame[mask > 0] = blended[mask > 0]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = max(1, round(CONTOUR_THICKNESS * (0.5 + progress)))
        cv2.drawContours(frame, contours, -1, color_bgr, thickness, cv2.LINE_AA)
        x0, y0, x1, y1 = bounds
        panel = frame[y0:y1, x0:x1].copy()
        black = np.zeros_like(panel)
        panel_alpha = min(0.86, 0.45 + 0.41 * progress)
        frame[y0:y1, x0:x1] = cv2.addWeighted(panel, 1.0 - panel_alpha, black, panel_alpha, 0.0)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color_bgr, 2, cv2.LINE_AA)
        font_scale = _panel_font_scale(frame.shape[1], lines)
        line_step = int(30 * font_scale + 9)
        y = y0 + line_step
        for line in lines:
            cv2.putText(
                frame,
                line,
                (x0 + 14, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (245, 248, 252),
                2,
                cv2.LINE_AA,
            )
            y += line_step
        frames.append(frame)
    return frames, bounds


def write_h264(path: Path, frames: list[np.ndarray]) -> None:
    if not frames:
        raise ValueError("cannot encode empty frame list")
    height, width = frames[0].shape[:2]
    # yuv420p requires even dimensions.
    width -= width % 2
    height -= height % 2
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=[
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.shape[:2] != frames[0].shape[:2]:
                raise ValueError("inconsistent frame dimensions")
            writer.send(np.ascontiguousarray(frame[:height, :width]))
    finally:
        writer.close()


def render_pair(
    candidate: Candidate, input_path: Path, target_path: Path
) -> dict[str, Any]:
    clean = load_clean_image(candidate.image_path)
    mask = rasterize_material_mask(candidate, clean.shape[1], clean.shape[0])
    input_frames, motion_masks = render_camera_motion(clean, mask)
    input_annotated_frames = render_input_frames(input_frames, motion_masks)
    target_frames, panel_bounds = render_target_frames(
        input_frames, motion_masks, candidate
    )
    write_h264(input_path, input_annotated_frames)
    write_h264(target_path, target_frames)
    return {
        "mask_pixel_count": int(np.count_nonzero(mask)),
        "mask_fraction": float(np.count_nonzero(mask) / mask.size),
        "panel_bounds": list(panel_bounds),
        "input_temporal_mode": "smooth-camera-zoom-and-pan-with-region-outline",
        "target_temporal_mode": "progressive-overlay-opacity-and-outline",
    }
