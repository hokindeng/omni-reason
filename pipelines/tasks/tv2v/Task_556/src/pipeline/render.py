"""Deterministic SA-FARI masklet rendering at the publisher's 6 FPS cadence."""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFilter
from pycocotools import mask as mask_utils

from . import config
from .sources import Candidate


def identity_color(index: int) -> tuple[int, int, int]:
    """Return a stable, text-free color for a masklet ordinal."""
    hue = (0.11 + index * 0.618033988749895) % 1.0
    saturation = 0.74 + 0.12 * (index % 2)
    value = 1.0
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, saturation, value))


def _writer(path: Path):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT),
        fps=config.ANNOTATION_FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=[
            "-crf", str(config.OUTPUT_CRF),
            "-threads", str(config.OUTPUT_THREADS),
            "-movflags", "+faststart",
        ],
    )
    writer.send(None)
    return writer


def render_pair(
    frame_root: Path,
    candidate: Candidate,
    input_path: Path,
    target_path: Path,
) -> dict[str, Any]:
    input_writer = _writer(input_path)
    target_writer = _writer(target_path)
    colors = [identity_color(index) for index, _ in enumerate(candidate.annotations)]
    annotated_frames: list[int] = []
    try:
        for frame_index, relative in enumerate(candidate.video["file_names"]):
            source_path = frame_root / relative
            if not source_path.is_file():
                raise FileNotFoundError(f"missing exact publisher frame: {source_path}")
            original = Image.open(source_path).convert("RGB")
            frame = np.asarray(
                original.resize(
                    (config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT),
                    Image.Resampling.LANCZOS,
                )
            ).copy()
            target = frame.copy()
            has_mask = False
            for annotation_index, annotation in enumerate(candidate.annotations):
                segmentation = annotation["segmentations"][frame_index]
                if segmentation is None:
                    continue
                mask = mask_utils.decode(segmentation).astype(np.uint8)
                if mask.ndim == 3:
                    mask = np.any(mask, axis=2).astype(np.uint8)
                if tuple(mask.shape) != (int(candidate.video["height"]), int(candidate.video["width"])):
                    raise ValueError(f"publisher mask geometry changed: {candidate.video_name}")
                mask = np.asarray(
                    Image.fromarray(mask * 255).resize(
                        (config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT),
                        Image.Resampling.NEAREST,
                    )
                ) > 0
                if not mask.any():
                    continue
                has_mask = True
                color = np.asarray(colors[annotation_index], dtype=np.uint8)
                target[mask] = (
                    (1.0 - config.MASK_ALPHA) * target[mask] + config.MASK_ALPHA * color
                ).round().astype(np.uint8)
                monochrome = Image.fromarray((mask * 255).astype(np.uint8))
                radius = config.CONTOUR_WIDTH if config.CONTOUR_WIDTH % 2 else config.CONTOUR_WIDTH + 1
                outside = np.asarray(monochrome.filter(ImageFilter.MaxFilter(radius)))
                inside = np.asarray(monochrome.filter(ImageFilter.MinFilter(radius)))
                target[outside > inside] = color
            if has_mask:
                annotated_frames.append(frame_index)
            input_writer.send(frame.tobytes())
            target_writer.send(target.tobytes())
    finally:
        input_writer.close()
        target_writer.close()
    if not annotated_frames:
        raise ValueError(f"candidate has no rendered publisher mask: {candidate.video_name}")
    return {
        "frame_count": len(candidate.video["file_names"]),
        "annotated_frame_indices": annotated_frames,
        "identity_colors_rgb": [list(color) for color in colors],
    }
