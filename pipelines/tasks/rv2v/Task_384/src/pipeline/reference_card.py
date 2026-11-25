"""Render the deterministic, query-answer-free Task 384 UI Reference."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import REFERENCE_HEIGHT, REFERENCE_VERSION, REFERENCE_WIDTH


COLORS = {
    "background": (5, 11, 18),
    "panel": (10, 20, 30),
    "pre": (103, 120, 138),
    "onset": (255, 181, 46),
    "contact": (36, 194, 119),
    "post": (125, 146, 255),
    "white": (235, 243, 250),
    "muted": (163, 180, 194),
    "line": (38, 58, 75),
}

HEADER = "STYLE REFERENCE ONLY - PLACEHOLDER LAYOUT"
SUBTITLE = (
    "Use the visual grammar. Infer all phase boundaries, marker positions, frames, "
    "and times from the Input."
)
FOOTER = "PLACEHOLDER SWATCHES - DO NOT COPY SEGMENT LENGTHS OR MARKER POSITION"
PHASE_LABELS = ("PRE-CONTACT", "CONTACT ONSET", "IN CONTACT", "POST-CONTACT")


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    *,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    bounds = draw.textbbox((0, 0), label, font=font)
    x = box[0] + (box[2] - box[0] - (bounds[2] - bounds[0])) / 2
    y = box[1] + (box[3] - box[1] - (bounds[3] - bounds[1])) / 2 - bounds[1]
    draw.text((x, y), label, font=font, fill=fill)


def render_reference_card(destination: Path) -> None:
    image = Image.new("RGB", (REFERENCE_WIDTH, REFERENCE_HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(image)

    draw.text(
        (48, 18),
        HEADER,
        font=_font(42),
        fill=COLORS["white"],
    )
    draw.text(
        (50, 66),
        SUBTITLE,
        font=_font(23),
        fill=COLORS["muted"],
    )
    draw.text(
        (1128, 28),
        REFERENCE_VERSION,
        font=_font(16),
        fill=COLORS["muted"],
    )

    labels = [
        (PHASE_LABELS[0], (48, 112, 362, 184), COLORS["pre"]),
        (PHASE_LABELS[1], (386, 112, 784, 184), COLORS["onset"]),
        (PHASE_LABELS[2], (808, 112, 1112, 184), COLORS["contact"]),
        (PHASE_LABELS[3], (1136, 112, 1488, 184), COLORS["post"]),
    ]
    for label, box, color in labels:
        draw.rounded_rectangle(box, radius=16, fill=COLORS["panel"], outline=color, width=4)
        _centered_text(draw, box, label, font=_font(34), fill=color)

    x0, x1, y0, y1 = 48, 1488, 222, 278
    draw.rounded_rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), radius=10, fill=COLORS["line"])
    segment_width = (x1 - x0) // 4
    for index, color in enumerate(
        (COLORS["pre"], COLORS["onset"], COLORS["contact"], COLORS["post"])
    ):
        left = x0 + index * segment_width
        right = x1 if index == 3 else x0 + (index + 1) * segment_width
        draw.rectangle((left, y0, right, y1), fill=color)
    cursor_x = x0 + 2 * segment_width
    draw.line((cursor_x, y0 - 16, cursor_x, y1 + 16), fill=COLORS["white"], width=6)
    draw.ellipse((cursor_x - 10, y0 + 18, cursor_x + 10, y0 + 38), fill=COLORS["white"])
    draw.text(
        (48, 288),
        FOOTER,
        font=_font(20),
        fill=COLORS["muted"],
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=False, compress_level=9)
