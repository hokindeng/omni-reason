"""Deterministic frame-aligned PhysInOne RGB/seg overlay rendering."""

from __future__ import annotations

import hashlib
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from . import config


def identity_color(label: int) -> tuple[int, int, int]:
    if not config.DYNAMIC_ID_MIN <= label <= config.DYNAMIC_ID_MAX:
        raise ValueError("only publisher dynamic IDs 128-255 receive colors")
    digest = hashlib.sha256(f"task668-physinone-id-{label}".encode()).digest()
    return tuple(64 + value % 192 for value in digest[:3])


def _writer(path: Path, width: int, height: int, fps: float):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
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


def _contour(mask: np.ndarray, width: int) -> np.ndarray:
    boundary = np.zeros_like(mask, dtype=bool)
    boundary[1:, :] |= mask[1:, :] != mask[:-1, :]
    boundary[:-1, :] |= mask[:-1, :] != mask[1:, :]
    boundary[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    boundary[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    expanded = boundary.copy()
    for _ in range(max(0, width - 1)):
        grown = expanded.copy()
        grown[1:, :] |= expanded[:-1, :]
        grown[:-1, :] |= expanded[1:, :]
        grown[:, 1:] |= expanded[:, :-1]
        grown[:, :-1] |= expanded[:, 1:]
        expanded = grown
    return expanded


def overlay_frame(rgb: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Color dynamic publisher IDs while preserving static scene pixels."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or seg.shape != rgb.shape[:2]:
        raise ValueError("RGB and segmentation geometry must match")
    labels = sorted(int(value) for value in np.unique(seg))
    overlay = rgb.copy()
    for label in labels:
        if not config.DYNAMIC_ID_MIN <= label <= config.DYNAMIC_ID_MAX:
            continue
        pixels = seg == label
        color = np.asarray(identity_color(label), dtype=np.float32)
        overlay[pixels] = (
            rgb[pixels].astype(np.float32) * (1.0 - config.MASK_ALPHA)
            + color * config.MASK_ALPHA
        ).astype(np.uint8)
    dynamic_pixels = (seg >= config.DYNAMIC_ID_MIN) & (seg <= config.DYNAMIC_ID_MAX)
    boundary = _contour(seg, config.CONTOUR_WIDTH) & dynamic_pixels
    for label in labels:
        if config.DYNAMIC_ID_MIN <= label <= config.DYNAMIC_ID_MAX:
            overlay[boundary & (seg == label)] = identity_color(label)
    return overlay


def render_pair(rgb_paths: list[Path], seg_paths: list[Path], output_input: Path, output_target: Path, fps: float) -> dict[str, object]:
    if not rgb_paths or len(rgb_paths) != len(seg_paths):
        raise ValueError("RGB and segmentation frame counts must be equal and non-zero")
    with Image.open(rgb_paths[0]) as image:
        image.load()
        width, height = image.size
    input_writer = _writer(output_input, width, height, fps)
    target_writer = _writer(output_target, width, height, fps)
    labels_seen: set[int] = set()
    first_source_index = int(rgb_paths[0].stem)
    try:
        for relative_index, (rgb_path, seg_path) in enumerate(zip(rgb_paths, seg_paths)):
            expected_index = first_source_index + relative_index
            if int(rgb_path.stem) != expected_index or int(seg_path.stem) != expected_index:
                raise ValueError("source frame indices must be contiguous and aligned")
            with Image.open(rgb_path) as image:
                image.load()
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            with np.load(seg_path) as archive:
                if archive.files != ["seg"]:
                    raise ValueError(f"unexpected NPZ keys: {seg_path}")
                stored = archive["seg"]
            if stored.shape != (height, width) or not np.isfinite(stored).all():
                raise ValueError(f"invalid segmentation geometry/value: {seg_path}")
            if not np.equal(stored, np.rint(stored)).all():
                raise ValueError(f"segmentation is not integer-valued: {seg_path}")
            seg = np.rint(stored).astype(np.int16)
            if int(seg.min()) < 0 or int(seg.max()) > 255:
                raise ValueError(f"segmentation value outside publisher encoding: {seg_path}")
            labels = sorted(int(value) for value in np.unique(seg))
            labels_seen.update(labels)
            overlay = overlay_frame(rgb, seg)
            input_writer.send(rgb.tobytes())
            target_writer.send(overlay.tobytes())
    finally:
        input_writer.close()
        target_writer.close()
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": len(rgb_paths),
        "labels_seen": sorted(labels_seen),
        "static_labels_seen": sorted(label for label in labels_seen if 1 <= label <= 127),
        "dynamic_labels_seen": sorted(label for label in labels_seen if 128 <= label <= 255),
        "identity_colors_rgb": {
            str(label): list(identity_color(label))
            for label in sorted(labels_seen)
            if config.DYNAMIC_ID_MIN <= label <= config.DYNAMIC_ID_MAX
        },
    }
