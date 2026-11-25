"""Deterministic fluorescence rendering and MP4 validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    CHANNEL_COLORS,
    CHANNEL_ORDER,
    FPS,
    FRAME_SIZE,
    FRAMES_PER_CHANNEL,
    HEADER_HEIGHT,
    HIGH_PERCENTILE,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    INPUT_FRAMES,
    LOW_PERCENTILE,
    MAX_DECODED_SOURCE_MAE,
    TARGET_FRAMES,
)

FOUR_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    sha256: str

    def metadata(self, role: str) -> dict[str, object]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_channel(array: np.ndarray, channel: str) -> tuple[np.ndarray, dict[str, object]]:
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"unknown channel: {channel}")
    if array.shape != (1080, 1080) or array.dtype != np.uint16:
        raise ValueError(f"{channel} must be one 1080x1080 uint16 plane")
    low, high = np.percentile(array, [LOW_PERCENTILE, HIGH_PERCENTILE])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(f"{channel} is blank or has an invalid dynamic range")
    normalized = np.clip((array.astype(np.float32) - low) / (high - low), 0.0, 1.0)
    color = np.asarray(CHANNEL_COLORS[channel], dtype=np.float32) / 255.0
    rgb = np.rint(normalized[..., None] * color * 255.0).astype(np.uint8)
    image = Image.fromarray(rgb, mode="RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (FRAME_SIZE, FRAME_SIZE), "black")
    canvas.paste(image, ((FRAME_SIZE - IMAGE_SIZE) // 2, HEADER_HEIGHT))
    ordinal = CHANNEL_ORDER.index(channel) + 1
    label = f"{channel}  |  channel {ordinal}/5"
    font = ImageFont.load_default(size=18)
    ImageDraw.Draw(canvas).text((14, 7), label, fill="white", font=font)
    stats = {
        "source_min": int(array.min()),
        "source_max": int(array.max()),
        "p005": float(low),
        "p995": float(high),
        "zero_fraction": float(np.mean(array == 0)),
        "saturated_fraction": float(np.mean(array == np.iinfo(np.uint16).max)),
    }
    return np.asarray(canvas), stats


def write_video(path: Path, frames: Iterable[np.ndarray]) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (FRAME_SIZE, FRAME_SIZE),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=16,
        ffmpeg_log_level="warning",
        output_params=[
            "-qp", "18",
            "-preset", "medium",
            "-bf", "0",
            "-refs", "1",
            "-g", str(FPS),
            "-keyint_min", str(FPS),
            "-sc_threshold", "0",
            "-threads", "1",
            "-movflags", "+faststart",
            "-map_metadata", "-1",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.shape != (FRAME_SIZE, FRAME_SIZE, 3) or frame.dtype != np.uint8:
                raise ValueError("video frame does not match the render contract")
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()


def channel_sequence_frames(rendered: dict[str, np.ndarray], channels: Iterable[str]):
    for channel in channels:
        for _ in range(FRAMES_PER_CHANNEL):
            yield rendered[channel]


def decode_video(path: Path) -> tuple[VideoFacts, list[np.ndarray]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode {path}")
    frames: list[np.ndarray] = []
    try:
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if width != FRAME_SIZE or height != FRAME_SIZE or abs(fps - FPS) > 1e-6:
        raise ValueError(f"media properties differ for {path}")
    facts = VideoFacts(width, height, fps, len(frames), sha256_file(path))
    return facts, frames


def validate_pair(
    input_path: Path, target_path: Path
) -> tuple[VideoFacts, VideoFacts, float]:
    input_facts, input_frames = decode_video(input_path)
    target_facts, target_frames = decode_video(target_path)
    if input_facts.num_frames != INPUT_FRAMES or target_facts.num_frames != TARGET_FRAMES:
        raise ValueError("Input/Target frame counts differ from the channel-sequence contract")
    prefix_mae = float(
        np.mean(
            np.abs(
                np.stack(input_frames).astype(np.int16)
                - np.stack(target_frames[:INPUT_FRAMES]).astype(np.int16)
            )
        )
    )
    if prefix_mae > 0.05:
        raise ValueError(f"Target DNA/RNA prefix differs from Input (MAE {prefix_mae:.6f})")
    representatives = [target_frames[i * FRAMES_PER_CHANNEL] for i in range(5)]
    if len({hashlib.sha256(frame.tobytes()).hexdigest() for frame in representatives}) != 5:
        raise ValueError("two rendered channel segments are unexpectedly identical")
    return input_facts, target_facts, prefix_mae


def validate_rendered_sources(
    input_path: Path,
    target_path: Path,
    rendered: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Prove each decoded segment still represents its exact rendered TIFF."""
    _, input_frames = decode_video(input_path)
    _, target_frames = decode_video(target_path)
    results: dict[str, dict[str, float]] = {}
    for channel_index, channel in enumerate(CHANNEL_ORDER):
        expected = rendered[channel].astype(np.int16)
        start = channel_index * FRAMES_PER_CHANNEL
        target_segment = target_frames[start : start + FRAMES_PER_CHANNEL]
        source_mae = float(
            np.mean(np.abs(np.stack(target_segment).astype(np.int16) - expected))
        )
        temporal_mae = max(
            float(np.mean(np.abs(frame.astype(np.int16) - target_segment[0].astype(np.int16))))
            for frame in target_segment
        )
        if source_mae > MAX_DECODED_SOURCE_MAE:
            raise ValueError(
                f"{channel} decoded segment differs from its Raw render "
                f"(MAE {source_mae:.6f} > {MAX_DECODED_SOURCE_MAE:.6f})"
            )
        if temporal_mae > 0.5:
            raise ValueError(f"{channel} hold segment contains visible temporal drift")
        results[channel] = {
            "decoded_source_mae": source_mae,
            "decoded_temporal_max_mae": temporal_mae,
        }
        if channel_index < len(INPUT_CHANNELS):
            input_start = channel_index * FRAMES_PER_CHANNEL
            input_segment = input_frames[input_start : input_start + FRAMES_PER_CHANNEL]
            input_source_mae = float(
                np.mean(np.abs(np.stack(input_segment).astype(np.int16) - expected))
            )
            if input_source_mae > MAX_DECODED_SOURCE_MAE:
                raise ValueError(
                    f"Input {channel} segment differs from its Raw render "
                    f"(MAE {input_source_mae:.6f} > "
                    f"{MAX_DECODED_SOURCE_MAE:.6f})"
                )
            results[channel]["input_decoded_source_mae"] = input_source_mae
    return results
