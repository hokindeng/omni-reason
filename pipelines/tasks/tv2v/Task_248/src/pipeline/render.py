from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

from .config import (
    BOX_THICKNESS_PIXELS,
    INSTANCE_COLORS_RGB,
    LABEL_PADDING_PIXELS,
)
from .source import BoundingBox, Candidate


def box_pixels(
    box: BoundingBox, *, width: int, height: int
) -> tuple[int, int, int, int]:
    left = max(0, math.floor(box.x))
    top = max(0, math.floor(box.y))
    right = min(width - 1, math.ceil(box.x + box.width) - 1)
    bottom = min(height - 1, math.ceil(box.y + box.height) - 1)
    if left > right or top > bottom:
        raise ValueError("Visible TAO bbox does not intersect the frame")
    return left, top, right, bottom


def instance_color(instance_number: int) -> tuple[int, int, int]:
    if not 1 <= instance_number <= len(INSTANCE_COLORS_RGB):
        raise ValueError(
            f"No frozen color for instance number {instance_number}; "
            f"palette supports {len(INSTANCE_COLORS_RGB)}"
        )
    return INSTANCE_COLORS_RGB[instance_number - 1]


def _font(height: int) -> ImageFont.ImageFont:
    size = max(14, min(36, round(height * 0.036)))
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10 fixture compatibility
        return ImageFont.load_default()


def _text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.2126 * background[0] + 0.7152 * background[1] + 0.0722 * background[2]
    return (0, 0, 0) if luminance >= 150 else (255, 255, 255)


def _label_rectangle(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    text_bbox = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    label_width = text_width + 2 * LABEL_PADDING_PIXELS
    label_height = text_height + 2 * LABEL_PADDING_PIXELS
    left, top, right, bottom = box
    label_left = min(left, max(0, width - label_width))
    if top >= label_height:
        label_top = top - label_height
    elif bottom + 1 + label_height <= height:
        label_top = bottom + 1
    else:
        label_top = min(top, max(0, height - label_height))
    return (
        label_left,
        label_top,
        min(width - 1, label_left + label_width - 1),
        min(height - 1, label_top + label_height - 1),
    )


def render_target_frame(
    candidate: Candidate,
    frame_index: int,
    source_image: Image.Image,
) -> Image.Image:
    """Render only target-category official boxes and stable instance labels."""
    if source_image.mode != "RGB":
        source_image = source_image.convert("RGB")
    target = source_image.copy()
    draw = ImageDraw.Draw(target)
    font = _font(target.height)
    frame_boxes = candidate.boxes_by_frame[frame_index]
    for instance_number in sorted(frame_boxes):
        color = instance_color(instance_number)
        rectangle = box_pixels(
            frame_boxes[instance_number], width=target.width, height=target.height
        )
        draw.rectangle(
            rectangle,
            outline=color,
            width=BOX_THICKNESS_PIXELS,
        )
        text = f"ID {instance_number}"
        label = _label_rectangle(
            draw=draw,
            text=text,
            font=font,
            box=rectangle,
            width=target.width,
            height=target.height,
        )
        draw.rectangle(label, fill=color)
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_x = label[0] + LABEL_PADDING_PIXELS - text_bbox[0]
        text_y = label[1] + LABEL_PADDING_PIXELS - text_bbox[1]
        draw.text(
            (text_x, text_y),
            text,
            font=font,
            fill=_text_color(color),
        )
    return target
