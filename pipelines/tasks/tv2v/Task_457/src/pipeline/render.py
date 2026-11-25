"""Deterministic number-only counterfactual outcome overlay."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def event_tile_states(candidate: Candidate) -> tuple[tuple[int, bool], ...]:
    """Return the exact one-based Prompt-to-Target tile mapping."""

    candidate.validate()
    return tuple(
        (event_number, candidate.event_happens(choice))
        for event_number, choice in enumerate(candidate.choices, start=1)
    )


def event_tile_bounds(
    width: int,
    height: int,
    choice_count: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return horizontally centered inclusive tile bounds."""

    config.validate()
    if width < 320 or height < config.bottom_outcome_panel_pixels + 80:
        raise ValueError("source frame is too small for the frozen Task 457 overlay")
    if not 1 <= choice_count <= config.maximum_visible_choices:
        raise ValueError("choice count is outside the frozen renderer range")
    total_width = (
        choice_count * config.outcome_tile_pixels
        + (choice_count - 1) * config.outcome_tile_gap_pixels
    )
    left = (width - total_width) // 2
    top = (
        height
        - config.bottom_outcome_panel_pixels
        + (config.bottom_outcome_panel_pixels - config.outcome_tile_pixels) // 2
    )
    return tuple(
        (
            left
            + index
            * (config.outcome_tile_pixels + config.outcome_tile_gap_pixels),
            top,
            left
            + index
            * (config.outcome_tile_pixels + config.outcome_tile_gap_pixels)
            + config.outcome_tile_pixels
            - 1,
            top + config.outcome_tile_pixels - 1,
        )
        for index in range(choice_count)
    )


def render_frame(
    frame: Image.Image,
    *,
    candidate: Candidate,
    frame_index: int,
    num_frames: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> Image.Image:
    """Return an RGB frame with only the frozen overlay regions changed."""
    config.validate()
    candidate.validate()
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    width, height = frame.size
    if width < 320 or height < config.bottom_outcome_panel_pixels + 80:
        raise ValueError("source frame is too small for the frozen Task 457 overlay")
    if not 0 <= frame_index < num_frames or num_frames <= 0:
        raise ValueError("frame index/count is invalid")

    canvas = frame.convert("RGBA")
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    panel_top = height - config.bottom_outcome_panel_pixels
    draw.rectangle(
        (0, panel_top, width, height),
        fill=(8, 12, 22, config.overlay_alpha),
    )

    font = _font(config.outcome_tile_number_font_pixels)
    states = event_tile_states(candidate)
    bounds = event_tile_bounds(width, height, len(states), config)
    for (event_number, happens), tile in zip(states, bounds):
        color = (
            config.outcome_happens_rgb
            if happens
            else config.outcome_not_happens_rgb
        )
        draw.rounded_rectangle(
            tile,
            radius=8,
            fill=(*color, 255),
            outline=(255, 255, 255, 220),
            width=2,
        )
        label = str(event_number)
        text_bounds = draw.textbbox((0, 0), label, font=font)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        center_x = (tile[0] + tile[2] + 1) // 2
        center_y = (tile[1] + tile[3] + 1) // 2
        draw.text(
            (
                center_x - text_width // 2 - text_bounds[0],
                center_y - text_height // 2 - text_bounds[1],
            ),
            label,
            font=font,
            fill=(255, 255, 255, 255),
        )

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def overlay_regions(
    width: int, height: int, config: PipelineConfig = DEFAULT_CONFIG
) -> list[dict[str, int]]:
    config.validate()
    return [
        {
            "x": 0,
            "y": height - config.bottom_outcome_panel_pixels,
            "width": width,
            "height": config.bottom_outcome_panel_pixels,
        },
    ]
