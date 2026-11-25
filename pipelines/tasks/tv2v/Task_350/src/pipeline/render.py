from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_closing

from .config import (
    CLASS_COLORS,
    CLASS_NAMES,
    MASK_ALPHA,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)
from .geometry import project_world_points


@dataclass(frozen=True)
class FrameSupport:
    masks: dict[int, np.ndarray]
    point_counts: dict[int, int]
    pixel_counts: dict[int, int]

    @property
    def total_pixels(self) -> int:
        if not self.masks:
            return 0
        union = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=bool)
        for mask in self.masks.values():
            union |= mask
        return int(np.count_nonzero(union))


def load_selected_points(
    sequence_root: Path, lidar_index: int
) -> tuple[np.ndarray, np.ndarray]:
    stem = f"{lidar_index:02d}"
    point_frame = pd.read_pickle(sequence_root / "lidar" / f"{stem}.pkl.gz")
    label_frame = pd.read_pickle(
        sequence_root / "annotations" / "semseg" / f"{stem}.pkl.gz"
    )
    labels = label_frame["class"].to_numpy(dtype=np.int16, copy=True)
    selected = np.isin(labels, tuple(CLASS_NAMES))
    points = point_frame.loc[selected, ["x", "y", "z"]].to_numpy(
        dtype=np.float64, copy=True
    )
    return points, labels[selected]


def build_support(
    points: np.ndarray,
    labels: np.ndarray,
    pose: dict[str, object],
    intrinsics: dict[str, float],
    *,
    source_width: int,
    source_height: int,
) -> FrameSupport:
    if len(points) == 0:
        return FrameSupport({}, {}, {})
    pixels, _depth, valid = project_world_points(
        points,
        pose,
        intrinsics,
        source_width=source_width,
        source_height=source_height,
        output_width=OUTPUT_WIDTH,
        output_height=OUTPUT_HEIGHT,
    )
    visible_labels = labels[valid]
    masks: dict[int, np.ndarray] = {}
    point_counts: dict[int, int] = {}
    pixel_counts: dict[int, int] = {}
    for class_id in CLASS_NAMES:
        rows = visible_labels == class_id
        count = int(np.count_nonzero(rows))
        if count == 0:
            continue
        mask = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=bool)
        xy = pixels[rows]
        mask[xy[:, 1], xy[:, 0]] = True
        mask = binary_dilation(mask, iterations=2)
        mask = binary_closing(mask, iterations=1)
        masks[class_id] = mask
        point_counts[class_id] = count
        pixel_counts[class_id] = int(np.count_nonzero(mask))
    return FrameSupport(masks, point_counts, pixel_counts)


def render_overlay(source: Image.Image, support: FrameSupport) -> Image.Image:
    frame = source.convert("RGB").resize(
        (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS
    )
    target = frame.copy()
    draw = ImageDraw.Draw(target)
    font = ImageFont.load_default(size=14)
    occupied_y = 6
    for class_id in CLASS_NAMES:
        mask = support.masks.get(class_id)
        if mask is None or not np.any(mask):
            continue
        color = CLASS_COLORS[class_id]
        alpha_mask = Image.fromarray(mask.astype(np.uint8) * MASK_ALPHA)
        target.paste(color, (0, 0), alpha_mask)
        ys, xs = np.nonzero(mask)
        anchor = (int(np.median(xs)), int(np.median(ys)))
        label = CLASS_NAMES[class_id]
        text_box = font.getbbox(label)
        width = text_box[2] - text_box[0] + 10
        height = text_box[3] - text_box[1] + 6
        x = min(max(anchor[0] + 6, 2), OUTPUT_WIDTH - width - 2)
        y = min(max(anchor[1] - height - 4, occupied_y), OUTPUT_HEIGHT - height - 2)
        occupied_y = min(OUTPUT_HEIGHT - height - 2, y + height + 3)
        draw.line((anchor[0], anchor[1], x, y + height // 2), fill=color, width=2)
        draw.rectangle((x, y, x + width, y + height), fill=color)
        luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
        text_color = (0, 0, 0) if luminance > 145 else (255, 255, 255)
        draw.text(
            (x + 5 - text_box[0], y + 3 - text_box[1]),
            label,
            font=font,
            fill=text_color,
        )
    return target
