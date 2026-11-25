"""Deterministic counter/outline rendering and lossless H.264 encoding."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BASE_OUTLINE_ALPHA, HIGHLIGHT_COLOR_RGB, OUTPUT_FPS


@dataclass(frozen=True)
class CounterLayout:
    font_size: int
    margin: int
    padding_x: int
    padding_y: int
    plate_width: int
    plate_height: int
    radius: int


def _counter_layout(*, width: int, height: int, max_count: int) -> CounterLayout:
    if width <= 0 or height <= 0:
        raise ValueError("Counter frame geometry must be positive")
    if max_count < 0:
        raise ValueError("Counter maximum must be non-negative")
    margin = max(4, round(min(width, height) * 0.028))
    target_size = max(18, round(height * 0.10))
    maximum_text = f"COUNT: {max_count}"
    for font_size in range(target_size, 9, -1):
        font = ImageFont.load_default(size=font_size)
        left, top, right, bottom = font.getbbox(maximum_text)
        padding_x = max(6, round(font_size * 0.28))
        padding_y = max(4, round(font_size * 0.20))
        plate_width = right - left + 2 * padding_x
        plate_height = bottom - top + 2 * padding_y
        if margin + plate_width <= width and margin + plate_height <= height:
            return CounterLayout(
                font_size=font_size,
                margin=margin,
                padding_x=padding_x,
                padding_y=padding_y,
                plate_width=plate_width,
                plate_height=plate_height,
                radius=max(4, round(font_size * 0.18)),
            )
    raise ValueError(
        f"Frame is too small for the frozen counter plate: {width}x{height}"
    )


def counter_plate_mask(
    *,
    width: int,
    height: int,
    max_count: int,
) -> tuple[np.ndarray, CounterLayout]:
    layout = _counter_layout(width=width, height=height, max_count=max_count)
    mask_image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_image)
    left = layout.margin
    top = layout.margin
    draw.rounded_rectangle(
        (
            left,
            top,
            left + layout.plate_width - 1,
            top + layout.plate_height - 1,
        ),
        radius=layout.radius,
        fill=255,
    )
    return np.asarray(mask_image, dtype=np.uint8) > 0, layout


def draw_counter(frame: np.ndarray, *, count: int, max_count: int) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Counter input must be one RGB frame")
    if not 0 <= count <= max_count:
        raise ValueError(f"Counter value {count} is outside [0, {max_count}]")
    height, width = frame.shape[:2]
    _, layout = counter_plate_mask(
        width=width,
        height=height,
        max_count=max_count,
    )
    font = ImageFont.load_default(size=layout.font_size)
    text = f"COUNT: {count}"
    left, top, _, _ = font.getbbox(text)
    base = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    plate_left = layout.margin
    plate_top = layout.margin
    draw.rounded_rectangle(
        (
            plate_left,
            plate_top,
            plate_left + layout.plate_width - 1,
            plate_top + layout.plate_height - 1,
        ),
        radius=layout.radius,
        fill=(0, 0, 0, 224),
    )
    draw.text(
        (
            plate_left + layout.padding_x - left,
            plate_top + layout.padding_y - top,
        ),
        text,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=1,
        stroke_fill=(255, 255, 255, 255),
    )
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def outline_band(mask: np.ndarray, *, width: int, height: int) -> np.ndarray:
    if mask.shape != (height, width):
        raise ValueError("Highlight mask geometry does not match the frame")
    thickness = max(2, min(width, height) // 240)
    kernel_size = 2 * thickness + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    source = mask.astype(np.uint8) * 255
    dilated = cv2.dilate(source, kernel, iterations=1)
    eroded = cv2.erode(source, kernel, iterations=1)
    return dilated != eroded


def outer_focus_halo(mask: np.ndarray, *, width: int, height: int) -> np.ndarray:
    if mask.shape != (height, width):
        raise ValueError("Focus mask geometry does not match the frame")
    thin = max(2, min(width, height) // 240)
    thick = max(thin + 3, min(width, height) // 90)
    source = mask.astype(np.uint8) * 255
    thin_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * thin + 1, 2 * thin + 1),
    )
    thick_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * thick + 1, 2 * thick + 1),
    )
    return cv2.dilate(source, thick_kernel) > cv2.dilate(source, thin_kernel)


def _blend_red(frame: np.ndarray, band: np.ndarray) -> None:
    red = np.asarray(HIGHLIGHT_COLOR_RGB, dtype=np.float32)
    pixels = frame[band].astype(np.float32)
    frame[band] = np.rint(
        (1.0 - BASE_OUTLINE_ALPHA) * pixels + BASE_OUTLINE_ALPHA * red
    ).astype(np.uint8)


def render_target(
    source: np.ndarray,
    *,
    count: int,
    max_count: int,
    outline_masks: tuple[np.ndarray, ...],
    focus_masks: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    height, width = source.shape[:2]
    if len(focus_masks) > 1:
        raise ValueError("Only one saturated focus halo may be rendered per frame")
    target = source.copy()
    change_region = np.zeros((height, width), dtype=np.bool_)
    for mask in outline_masks:
        band = outline_band(mask, width=width, height=height)
        _blend_red(target, band)
        change_region |= band
    for mask in focus_masks:
        core = outline_band(mask, width=width, height=height)
        halo = outer_focus_halo(mask, width=width, height=height)
        target[core | halo] = HIGHLIGHT_COLOR_RGB
        change_region |= core | halo
    plate_mask, _ = counter_plate_mask(
        width=width,
        height=height,
        max_count=max_count,
    )
    target = draw_counter(target, count=count, max_count=max_count)
    change_region |= plate_mask
    return target, change_region


class RawVideoEncoder:
    def __init__(
        self,
        *,
        ffmpeg: str,
        destination: Path,
        width: int,
        height: int,
    ):
        command = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{OUTPUT_FPS:g}",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-an",
            "-vf",
            (
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709:"
                "flags=accurate_rnd+full_chroma_int,format=yuv444p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-threads",
            "1",
            "-x264-params",
            (
                "keyint=6:min-keyint=6:scenecut=0:"
                "colorprim=bt709:transfer=bt709:colormatrix=bt709"
            ),
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            str(destination),
        ]
        self.destination = destination
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("FFmpeg encoder stdin is unavailable")
        self.process.stdin.write(frame.tobytes())

    def finish(self) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg encoder pipes are unavailable")
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        return_code = self.process.wait()
        self.process.stderr.close()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg failed for {self.destination.name}: {stderr.strip()}"
            )

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stderr is not None and not self.process.stderr.closed:
            self.process.stderr.close()


def probe_video(ffprobe: str, path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout)["streams"]
    video_streams = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    audio_streams = [
        stream for stream in streams if stream.get("codec_type") == "audio"
    ]
    if len(video_streams) != 1 or audio_streams:
        raise ValueError(f"Expected one video stream and no audio: {path}")
    stream = video_streams[0]
    return {
        "codec_name": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "pixel_format": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
    }


def decoder(ffmpeg: str, path: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
