"""Decode, normalize, annotate, and encode the deterministic four-file videos."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config
from .sources import DataUnit


def resize_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] == config.OUTPUT_WIDTH and frame.shape[0] == config.OUTPUT_HEIGHT:
        return frame.astype(np.uint8, copy=False)
    source_height, source_width = frame.shape[:2]
    scale = min(config.OUTPUT_WIDTH / source_width, config.OUTPUT_HEIGHT / source_height)
    width = max(1, round(source_width * scale))
    height = max(1, round(source_height * scale))
    resized = Image.fromarray(frame.astype(np.uint8, copy=False), mode="RGB").resize(
        (width, height), Image.Resampling.BILINEAR
    )
    canvas = Image.new("RGB", (config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT), (0, 0, 0))
    canvas.paste(resized, ((config.OUTPUT_WIDTH - width) // 2, (config.OUTPUT_HEIGHT - height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def _decode_indices(
    path: Path, source_frames: int, temporal_view: str
) -> tuple[list[np.ndarray], int, dict[str, float | int | list[int]]]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        start_frame, end_frame = config.frame_bounds(source_frames, temporal_view)
        indices = [
            int(value)
            for value in np.rint(
                np.linspace(start_frame, end_frame, config.OUTPUT_FRAMES)
            ).astype(np.int64)
        ]
        wanted = set(int(index) for index in indices)
        selected: dict[int, np.ndarray] = {}
        count = 0
        for frame in reader:
            if not isinstance(frame, np.ndarray):
                frame = np.frombuffer(frame, dtype=np.uint8).reshape((int(stream["size"][1]), int(stream["size"][0]), 3))
            if count in wanted:
                selected[count] = frame.copy()
            count += 1
    finally:
        reader.close()
    frames = [selected[index] for index in indices if index in selected]
    fps = float(stream["fps"])
    return frames, count, {
        "source_fps": fps,
        "selected_frame_indices": indices,
        "selected_start_frame": start_frame,
        "selected_end_frame": end_frame,
    }


def decode_selected(
    path: Path, temporal_view: str
) -> tuple[list[np.ndarray], dict[str, float | int | list[int]]]:
    probed_frames, source_seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    source_frames = int(probed_frames)
    if source_frames <= 0:
        raise ValueError(f"source video has no decodable frames: {path}")
    frames, decoded_frames, stream = _decode_indices(path, source_frames, temporal_view)
    # Some AVI/index combinations make ffmpeg's frame-count probe differ by one. The complete
    # sequential decode is authoritative; replay once with that count so the last-frame endpoint
    # and duration remain deterministic rather than silently dropping a frame.
    if decoded_frames != source_frames:
        source_frames = decoded_frames
        frames, decoded_frames, stream = _decode_indices(path, source_frames, temporal_view)
    if decoded_frames != source_frames:
        raise ValueError(f"frame count is not stable across complete decodes: {source_frames} != {decoded_frames}")
    if len(frames) != config.OUTPUT_FRAMES:
        raise ValueError(f"source video could not supply all selected frames: {path}")
    fps = float(stream["source_fps"])
    return frames, {
        "source_frames": source_frames,
        "source_seconds": float(source_seconds),
        "source_fps": fps,
        "output_fps": config.OUTPUT_FPS,
        "selected_frame_indices": stream["selected_frame_indices"],
        "selected_start_frame": stream["selected_start_frame"],
        "selected_end_frame": stream["selected_end_frame"],
    }


@lru_cache(maxsize=None)
def _font(size: int):
    return ImageFont.load_default(size=size)


def annotate(
    frame: np.ndarray,
    unit: DataUnit,
    selected_start_seconds: float,
    selected_end_seconds: float,
    complete_end_seconds: float,
) -> np.ndarray:
    image = Image.fromarray(resize_rgb(frame), mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    top = config.OUTPUT_HEIGHT - config.BAR_HEIGHT
    draw.rectangle((0, top, config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT), fill=(8, 18, 28, 230))
    draw.rectangle((0, top, config.OUTPUT_WIDTH, top + 3), fill=(42, 205, 190, 255))
    finding = f"Finding: {unit.source.finding}"
    context = f"Location: {unit.source.location}   |   View: {unit.temporal_view}"
    interval = (
        f"Selected: {selected_start_seconds:.1f}-{selected_end_seconds:.1f}s"
        f"   |   Complete: 0.0-{complete_end_seconds:.1f}s"
    )
    lines = (
        (finding, 7, 13, (245, 248, 250, 255)),
        (context, 26, 12, (222, 235, 240, 255)),
        (interval, 45, 11, (178, 210, 220, 255)),
    )
    for text, offset, size, color in lines:
        font = _font(size)
        if draw.textlength(text, font=font) > config.OUTPUT_WIDTH - 24:
            raise ValueError(f"information bar text does not fit for {unit.sample_id}: {text!r}")
        draw.text((12, top + offset), text, fill=color, font=font)
    return np.asarray(image, dtype=np.uint8)


def encode(frames: list[np.ndarray], path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path), (config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT), fps=float(fps),
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=[
            "-movflags", "+faststart",
            "-crf", str(config.OUTPUT_CRF),
            "-preset", config.OUTPUT_PRESET,
            "-threads", str(config.OUTPUT_THREADS),
        ],
    )
    try:
        writer.send(None)
        for frame in frames:
            writer.send(resize_rgb(frame))
    finally:
        writer.close()
