"""Deterministic blank and answer-panel renderer for Task 328."""

from __future__ import annotations

from itertools import product
import os
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageDraw, ImageFont


PANEL_SIZE = (512, 512)
STATUSES = ("GRASPING", "NOT GRASPING")
NAVY = "#0b1c2e"
CARD = "#172f43"
WHITE = "#eaf4f8"
MUTED = "#a9bccb"
CYAN = "#68d3e7"
AMBER = "#f6c56a"


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    root = Path(os.environ.get("TASK328_FONT_DIR", "/usr/share/fonts/truetype/dejavu"))
    environment_name = "TASK328_FONT_BOLD" if bold else "TASK328_FONT_REGULAR"
    default_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(os.environ.get(environment_name, str(root / default_name)))
    return ImageFont.truetype(str(path), size)


def validate_annotation(
    object_names: tuple[str, str] | list[str],
    answers: Mapping[str, Mapping[str, str]] | None,
) -> None:
    if len(object_names) != 2 or len(set(object_names)) != 2:
        raise ValueError("exactly two distinct object names are required")
    if any(not isinstance(name, str) or not name.strip() for name in object_names):
        raise ValueError("object names must be non-empty strings")
    if answers is None:
        return
    if set(answers) != {"left", "right"}:
        raise ValueError("answers must cover both anatomical hands")
    for hand in ("left", "right"):
        answer = answers[hand]
        if set(answer) != {"object", "status"}:
            raise ValueError("each answer must contain only object and status")
        if answer["object"] not in object_names:
            raise ValueError("hand object must be one of the two displayed names")
        if answer["status"] not in STATUSES:
            raise ValueError("unsupported grasp status")


def render_panel(
    object_names: tuple[str, str] | list[str],
    answers: Mapping[str, Mapping[str, str]] | None = None,
) -> Image.Image:
    """Render a blank question panel or the selected answer panel."""
    validate_annotation(object_names, answers)
    canvas = Image.new("RGB", PANEL_SIZE, NAVY)
    draw = ImageDraw.Draw(canvas)

    def text(
        x: int,
        y: int,
        value: str,
        size: int = 18,
        color: str = WHITE,
        *,
        bold: bool = False,
        right: int = 490,
        bottom: int = 506,
    ) -> None:
        face = _font(size, bold=bold)
        bounds = draw.textbbox((x, y), value, font=face)
        if bounds[2] > right or bounds[3] > bottom:
            raise ValueError(f"panel text overflow: {value!r}")
        draw.text((x, y), value, font=face, fill=color)

    def option(x: int, y: int, width: int, height: int, label: str, selected: bool) -> None:
        draw.rounded_rectangle(
            (x, y, x + width, y + height),
            radius=10,
            fill="#403a2d" if selected else "#102637",
            outline=AMBER if selected else "#36546b",
            width=2 if selected else 1,
        )
        center_y = y + height // 2
        draw.rounded_rectangle(
            (x + 12, center_y - 8, x + 28, center_y + 8),
            radius=4,
            fill=AMBER if selected else "#102637",
            outline=AMBER if selected else MUTED,
            width=1,
        )
        if selected:
            draw.line(
                (x + 16, center_y, x + 19, center_y + 3, x + 25, center_y - 4),
                fill=NAVY,
                width=2,
            )
        face = _font(17, bold=selected)
        lines: list[str] = []
        current = ""
        for word in label.split():
            proposed = (current + " " + word).strip()
            if draw.textlength(proposed, font=face) > width - 52:
                if not current:
                    raise ValueError("object name contains an overlong word")
                lines.append(current)
                current = word
            else:
                current = proposed
        lines.append(current)
        if len(lines) > 2:
            raise ValueError("object name needs more than two lines")
        start_y = center_y - (len(lines) * 21) // 2 - 2
        for index, line in enumerate(lines):
            text(
                x + 40,
                start_y + index * 21,
                line,
                17,
                bold=selected,
                right=x + width - 10,
                bottom=y + height - 3,
            )

    text(26, 17, "BIMANUAL OBSERVATION", 13, CYAN, bold=True)
    text(24, 40, "Hand-object grasp", 28, bold=True)
    draw.rounded_rectangle((26, 82, 87, 85), radius=2, fill=AMBER)
    text(102, 76, "Left / right refer to the robot", 16, MUTED)
    for hand, title, y, accent in (
        ("left", "LEFT HAND", 112, CYAN),
        ("right", "RIGHT HAND", 286, AMBER),
    ):
        draw.rounded_rectangle((16, y, 496, y + 158), radius=18, fill=CARD, outline="#2a465d")
        draw.rounded_rectangle((16, y + 21, 20, y + 136), radius=2, fill=accent)
        draw.rounded_rectangle(
            (32, y + 16, 62, y + 46),
            radius=9,
            fill="#23465b" if hand == "left" else "#4a4030",
        )
        text(40, y + 20, title[0], 19, accent, bold=True, right=60, bottom=y + 45)
        text(74, y + 19, title, 21, bold=True, bottom=y + 46)
        answer = None if answers is None else answers[hand]
        for index, name in enumerate(object_names):
            option(
                32 + 232 * index,
                y + 58,
                216,
                46,
                name,
                answer is not None and answer["object"] == name,
            )
        for index, status in enumerate(STATUSES):
            option(
                32 + 232 * index,
                y + 113,
                216,
                32,
                status,
                answer is not None and answer["status"] == status,
            )
    text(27, 466, "GRASPING  Visible wrap or pinch", 16, MUTED)
    text(27, 483, "NOT GRASPING  Clearly not grasping", 16, MUTED)
    return canvas


def compose(source: Image.Image, panel: Image.Image) -> Image.Image:
    if source.size != (512, 512) or panel.size != PANEL_SIZE:
        raise ValueError("native 512x512 source and panel are required")
    output = Image.new("RGB", (1024, 512))
    output.paste(source, (0, 0))
    output.paste(panel, (512, 0))
    return output


def exercise_layout(object_pairs: list[tuple[str, str]]) -> int:
    """Render every answer combination for deterministic layout coverage."""
    count = 0
    for names in object_pairs:
        render_panel(names)
        count += 1
        choices = list(product(names, STATUSES))
        for left, right in product(choices, repeat=2):
            render_panel(
                names,
                {
                    "left": dict(zip(("object", "status"), left)),
                    "right": dict(zip(("object", "status"), right)),
                },
            )
            count += 1
    return count
