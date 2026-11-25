"""Browser-compatible lossless-YUV MP4 writing and overlay verification."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .config import (
    FPS,
    VIDEO_CHROMA_GUARD_PIXELS,
    VIDEO_CODEC,
    VIDEO_COLOR_RANGE,
    VIDEO_COLOR_SPACE,
    VIDEO_CRF,
    VIDEO_INPUT_PIXEL_FORMAT,
    VIDEO_OUTPUT_PIXEL_FORMAT,
)


def probe_video_encoding(path: Path) -> dict[str, str | bool]:
    """Inspect the input stream metadata using the same isolated ffmpeg binary."""
    result = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    input_description = result.stderr.split("Stream mapping:", 1)[0]
    video_lines = [line for line in input_description.splitlines() if "Video:" in line]
    if len(video_lines) != 1:
        raise ValueError("expected exactly one input video stream")
    video_line = video_lines[0]
    codec = re.search(r"Video:\s*([^\s,(]+)", video_line)
    pixel_format = re.search(r"\),\s*([^\s,(]+)(?:\(|,)", video_line)
    encoder = re.search(r"encoder\s*:\s*([^\n]*libx264(?:rgb)?)", input_description)
    if codec is None or pixel_format is None or encoder is None:
        raise ValueError("could not identify H.264 encoding")
    return {
        "codec": codec.group(1),
        "profile_high_444_predictive": "High 4:4:4 Predictive" in video_line,
        "pixel_format": pixel_format.group(1),
        "encoder": encoder.group(1).strip(),
        "has_audio": "Audio:" in input_description,
    }


class LosslessVideoWriter:
    def __init__(self, path: Path, width: int, height: int) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.frames = 0
        self.process = subprocess.Popen(
            [
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", VIDEO_INPUT_PIXEL_FORMAT,
                "-s:v", f"{width}x{height}", "-r", str(FPS), "-i", "-",
                "-an", "-c:v", VIDEO_CODEC, "-crf", str(VIDEO_CRF),
                "-preset", "medium", "-pix_fmt", VIDEO_OUTPUT_PIXEL_FORMAT,
                "-colorspace", VIDEO_COLOR_SPACE, "-color_range", VIDEO_COLOR_RANGE,
                "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.shape != (self.height, self.width, 3) or frame_rgb.dtype != np.uint8:
            raise ValueError("video frame shape/dtype mismatch")
        if self.process.stdin is None:
            raise RuntimeError("video writer stdin is unavailable")
        self.process.stdin.write(frame_rgb.tobytes(order="C"))
        self.frames += 1

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = ""
        if self.process.stderr is not None:
            stderr = self.process.stderr.read().decode("utf-8", errors="replace")
            self.process.stderr.close()
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg encode failed: {stderr[-2000:]}")
        if self.frames <= 0 or not self.path.is_file():
            raise RuntimeError("lossless video writer produced no frames")


@dataclass(frozen=True)
class PackedMask:
    height: int
    width: int
    payload: bytes

    @classmethod
    def from_mask(cls, mask: np.ndarray) -> "PackedMask":
        binary = np.asarray(mask > 0, dtype=np.uint8)
        if VIDEO_CHROMA_GUARD_PIXELS:
            diameter = VIDEO_CHROMA_GUARD_PIXELS * 2 + 1
            kernel = np.ones((diameter, diameter), dtype=np.uint8)
            binary = cv2.dilate(binary, kernel, iterations=1)
        return cls(binary.shape[0], binary.shape[1], np.packbits(binary).tobytes())

    def unpack(self) -> np.ndarray:
        count = self.height * self.width
        values = np.unpackbits(np.frombuffer(self.payload, dtype=np.uint8), count=count)
        return values.reshape(self.height, self.width).astype(bool)


def decode_rgb_frames(path: Path, width: int, height: int) -> Iterator[np.ndarray]:
    process = subprocess.Popen(
        [
            get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None:
        raise RuntimeError("ffmpeg decode stdout is unavailable")
    frame_bytes = width * height * 3
    try:
        while True:
            payload = process.stdout.read(frame_bytes)
            if not payload:
                break
            if len(payload) != frame_bytes:
                raise RuntimeError("ffmpeg returned a truncated RGB frame")
            yield np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
    finally:
        process.stdout.close()
        stderr = ""
        if process.stderr is not None:
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            process.stderr.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg decode failed: {stderr[-2000:]}")


def verify_decoded_overlay_contract(
    input_video: Path,
    target_video: Path,
    masks: list[PackedMask],
    width: int,
    height: int,
) -> dict[str, int | bool]:
    input_frames = decode_rgb_frames(input_video, width, height)
    target_frames = decode_rgb_frames(target_video, width, height)
    frame_count = changed_pixels = outside_violations = overlay_mask_pixels = 0
    sentinel = object()
    for frame_count, values in enumerate(
        zip_longest(input_frames, target_frames, masks, fillvalue=sentinel), start=1
    ):
        input_frame, target_frame, packed = values
        if input_frame is sentinel or target_frame is sentinel or packed is sentinel:
            raise ValueError("Input/Target/mask frame counts differ")
        mask = packed.unpack()
        changed = np.any(input_frame != target_frame, axis=2)
        overlay_mask_pixels += int(np.count_nonzero(mask))
        outside_violations += int(np.count_nonzero(changed & ~mask))
        changed_pixels += int(np.count_nonzero(changed))
    if frame_count != len(masks):
        raise ValueError("decoded frame count differs from overlay mask count")
    if outside_violations:
        raise ValueError("decoded Target changed pixels outside the overlay mask")
    no_visible_overlay = overlay_mask_pixels == 0
    if changed_pixels <= 0 and not no_visible_overlay:
        raise ValueError(
            "decoded Target contains no visible overlay change despite a non-empty mask"
        )
    return {
        "frame_count": frame_count,
        "changed_pixels": changed_pixels,
        "overlay_mask_pixels": overlay_mask_pixels,
        "no_visible_overlay": no_visible_overlay,
        "outside_overlay_violations": outside_violations,
        "outside_overlay_identity": True,
        "overlay_guard_pixels": VIDEO_CHROMA_GUARD_PIXELS,
    }
