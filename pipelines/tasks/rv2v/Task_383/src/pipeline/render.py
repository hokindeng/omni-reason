from __future__ import annotations

import io
import subprocess
import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import (
    FPS,
    FRAME_COUNT,
    GREEN,
    HEIGHT,
    PANEL_HEIGHT,
    PANEL_LABELS,
    PANEL_WIDTH,
    POSITIONS,
    WIDTH,
)


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def instruction_card(instruction: str, destination: Path) -> None:
    image = Image.new("RGB", (WIDTH, 180), (13, 20, 31))
    draw = ImageDraw.Draw(image)
    draw.text((28, 20), "NATURAL-LANGUAGE REFERENCE", fill=(108, 220, 151), font=_font(18))
    lines = textwrap.wrap(instruction, width=58)
    draw.multiline_text((28, 58), "\n".join(lines), fill="white", font=_font(29), spacing=8)
    image.save(destination, format="PNG", optimize=False)


def _mark_match(image: Image.Image, correct_index: int) -> None:
    draw = ImageDraw.Draw(image)
    x, y = POSITIONS[correct_index]
    draw.text((x + 2, y - 16), PANEL_LABELS[correct_index], fill=GREEN, font=_font(12))
    # Four outside-only bars preserve every source-panel pixel exactly.
    draw.rectangle((x - 6, y - 6, x - 1, y + PANEL_HEIGHT + 5), fill=GREEN)
    draw.rectangle((x + PANEL_WIDTH, y - 6, x + PANEL_WIDTH + 5, y + PANEL_HEIGHT + 5), fill=GREEN)
    draw.rectangle((x, y - 6, x + PANEL_WIDTH - 1, y - 1), fill=GREEN)
    draw.rectangle((x, y + PANEL_HEIGHT, x + PANEL_WIDTH - 1, y + PANEL_HEIGHT + 5), fill=GREEN)
    draw.rectangle((x + 22, y - 16, x + 81, y - 2), fill=GREEN)
    draw.text((x + 27, y - 16), "MATCH", fill=(3, 22, 11), font=_font(11))


def _canvas(candidate_frames: list[bytes], correct_index: int | None) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (5, 8, 12))
    draw = ImageDraw.Draw(image)
    for index, (raw, (x, y)) in enumerate(zip(candidate_frames, POSITIONS)):
        panel = Image.open(io.BytesIO(raw)).convert("RGB")
        if panel.size != (PANEL_WIDTH, PANEL_HEIGHT):
            panel = panel.resize((PANEL_WIDTH, PANEL_HEIGHT), Image.Resampling.LANCZOS)
        image.paste(panel, (x, y))
        draw.text((x + 2, y - 16), PANEL_LABELS[index], fill=(205, 214, 224), font=_font(12))
    if correct_index is not None:
        _mark_match(image, correct_index)
    return image


def _ffmpeg(destination: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-threads", "1", "-movflags", "+faststart", str(destination),
        ],
        stdin=subprocess.PIPE,
    )


def render_pair(candidates: list[list[bytes]], correct_index: int, input_path: Path, target_path: Path) -> None:
    if len(candidates) != 4 or any(len(frames) != FRAME_COUNT for frames in candidates):
        raise ValueError("render requires four complete 120-frame candidates")
    input_process = _ffmpeg(input_path)
    target_process = _ffmpeg(target_path)
    try:
        assert input_process.stdin and target_process.stdin
        for frame_index in range(FRAME_COUNT):
            current = [candidate[frame_index] for candidate in candidates]
            input_frame = _canvas(current, None)
            target_frame = input_frame.copy()
            _mark_match(target_frame, correct_index)
            input_process.stdin.write(input_frame.tobytes())
            target_process.stdin.write(target_frame.tobytes())
    finally:
        if input_process.stdin:
            input_process.stdin.close()
        if target_process.stdin:
            target_process.stdin.close()
    input_code = input_process.wait()
    target_code = target_process.wait()
    if input_code or target_code:
        raise RuntimeError(f"ffmpeg failed input={input_code} target={target_code}")
