"""Deterministic board rasterization and H.264 encoding."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import chess
from PIL import Image, ImageDraw, ImageFont

from .config import FPS, HEIGHT, NUM_FRAMES, WIDTH

LIGHT = "#e8dcc5"
DARK = "#708090"
LAST_LIGHT = "#d7c75f"
LAST_DARK = "#b6a63f"
WHITE_PIECE = "#f7f3e8"
BLACK_PIECE = "#27313a"
OUTLINE = "#111820"


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def render_board(board: chess.Board, orientation: str, last_move: chess.Move | None) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#20262c")
    draw = ImageDraw.Draw(image)
    square = WIDTH // 8
    flipped = orientation == "black"
    highlighted = set() if last_move is None else {last_move.from_square, last_move.to_square}
    for screen_rank in range(8):
        for screen_file in range(8):
            file_index = 7 - screen_file if flipped else screen_file
            rank_index = screen_rank if flipped else 7 - screen_rank
            sq = chess.square(file_index, rank_index)
            is_light = (file_index + rank_index) % 2 == 1
            color = LIGHT if is_light else DARK
            if sq in highlighted:
                color = LAST_LIGHT if is_light else LAST_DARK
            x0, y0 = screen_file * square, screen_rank * square
            draw.rectangle((x0, y0, x0 + square - 1, y0 + square - 1), fill=color)
            piece = board.piece_at(sq)
            if piece is None:
                continue
            fill = WHITE_PIECE if piece.color == chess.WHITE else BLACK_PIECE
            center = (x0 + square // 2, y0 + square // 2)
            radius = 23
            draw.ellipse(
                (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
                fill=fill,
                outline=OUTLINE,
                width=3,
            )
            letter = piece.symbol().upper()
            letter_fill = BLACK_PIECE if piece.color == chess.WHITE else WHITE_PIECE
            draw.text(center, letter, font=_font(32), fill=letter_fill, anchor="mm", stroke_width=1)
    return image


def timeline(states: list[tuple[chess.Board, chess.Move | None]], orientation: str) -> list[Image.Image]:
    if not states:
        raise ValueError("timeline requires at least one state")
    frames: list[Image.Image] = []
    for index in range(NUM_FRAMES):
        if index < 9:
            state_index = 0
        else:
            state_index = min(len(states) - 1, 1 + ((index - 9) * max(1, len(states) - 1)) // (NUM_FRAMES - 9))
        board, move = states[state_index]
        frames.append(render_board(board, orientation, move))
    return frames


def encode_video(frames: list[Image.Image], output: Path) -> None:
    if len(frames) != NUM_FRAMES:
        raise ValueError(f"expected {NUM_FRAMES} frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task452-frames-") as name:
        root = Path(name)
        for index, frame in enumerate(frames):
            frame.save(root / f"frame-{index:03d}.png", format="PNG", compress_level=9)
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(FPS), "-i", str(root / "frame-%03d.png"),
            "-frames:v", str(NUM_FRAMES), "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-movflags", "+faststart", str(output),
        ]
        subprocess.run(command, check=True)
