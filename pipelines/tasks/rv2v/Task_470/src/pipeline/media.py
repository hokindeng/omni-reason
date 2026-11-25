"""Deterministic MP4 encoding and semantic media validation for Task 470."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np

from .config import (
    FPS,
    HISTORY_FRAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAX_TARGET_FRAMES,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    codec: str
    pixel_format: str
    duration_seconds: float
    sha256: str
    size: int

    def metadata(self, role: str) -> dict[str, Any]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


@dataclass(frozen=True)
class DecodedVideo:
    facts: VideoFacts
    frames: np.ndarray


@dataclass(frozen=True)
class ImageFacts:
    width: int
    height: int
    sha256: str
    size: int

    def reference_metadata(self, path: str) -> dict[str, Any]:
        return {
            "path": path,
            "mime_type": "image/png",
            "bytes": self.size,
            "sha256": self.sha256,
            "properties": {"width": self.width, "height": self.height},
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_video(path: Path, frames: np.ndarray, *, fps: int = FPS) -> None:
    """Write one create-only deterministic H.264/yuv420p MP4."""
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.dtype != np.uint8
        or len(frames) == 0
    ):
        raise ValueError("video frames must be non-empty uint8 RGB arrays")
    height, width = (int(value) for value in frames.shape[1:3])
    if width % 2 or height % 2 or fps <= 0:
        raise ValueError("H.264/yuv420p dimensions must be even and fps positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        output_params=[
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes(order="C"))
    finally:
        writer.close()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"video encoder did not create a payload: {path}")


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_png(path: Path, frame: np.ndarray) -> None:
    """Write one deterministic, lossless RGB PNG without an optional dependency."""
    if path.exists():
        raise FileExistsError(f"refusing to overwrite reference image: {path}")
    if (
        frame.ndim != 3
        or frame.shape[-1] != 3
        or frame.dtype != np.uint8
        or frame.size == 0
    ):
        raise ValueError("reference image must be a non-empty uint8 RGB array")
    height, width = (int(value) for value in frame.shape[:2])
    rows = b"".join(
        b"\x00" + np.ascontiguousarray(row).tobytes(order="C") for row in frame
    )
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(
            "IHDR".encode("ascii"),
            struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
        )
        + _png_chunk("IDAT".encode("ascii"), zlib.compress(rows, level=9))
        + _png_chunk("IEND".encode("ascii"), b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def decode_png(path: Path) -> tuple[ImageFacts, np.ndarray]:
    payload = path.read_bytes()
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"reference image is not PNG: {path}")
    offset = 8
    width = height = 0
    compressed = bytearray()
    saw_end = False
    while offset < len(payload):
        if offset + 12 > len(payload):
            raise ValueError(f"reference PNG chunk is truncated: {path}")
        size = struct.unpack(">I", payload[offset : offset + 4])[0]
        kind = payload[offset + 4 : offset + 8]
        data_start = offset + 8
        data_end = data_start + size
        crc_end = data_end + 4
        if crc_end > len(payload):
            raise ValueError(f"reference PNG payload is truncated: {path}")
        data = payload[data_start:data_end]
        expected_crc = struct.unpack(">I", payload[data_end:crc_end])[0]
        if (zlib.crc32(kind + data) & 0xFFFFFFFF) != expected_crc:
            raise ValueError(f"reference PNG CRC differs: {path}")
        if kind == b"IHDR":
            if len(data) != 13:
                raise ValueError(f"reference PNG IHDR differs: {path}")
            width, height, depth, color, compression, filtering, interlace = (
                struct.unpack(">IIBBBBB", data)
            )
            if (depth, color, compression, filtering, interlace) != (8, 2, 0, 0, 0):
                raise ValueError(f"reference PNG encoding differs: {path}")
        elif kind == b"IDAT":
            compressed.extend(data)
        elif kind == b"IEND":
            saw_end = True
            if crc_end != len(payload):
                raise ValueError(f"reference PNG has trailing bytes: {path}")
        offset = crc_end
    if not saw_end or width <= 0 or height <= 0 or not compressed:
        raise ValueError(f"reference PNG structure differs: {path}")
    raw = zlib.decompress(bytes(compressed))
    row_bytes = width * 3
    if len(raw) != height * (row_bytes + 1):
        raise ValueError(f"reference PNG decoded byte count differs: {path}")
    rows = []
    for index in range(height):
        start = index * (row_bytes + 1)
        if raw[start] != 0:
            raise ValueError(f"reference PNG uses an unsupported row filter: {path}")
        rows.append(
            np.frombuffer(raw[start + 1 : start + 1 + row_bytes], dtype=np.uint8)
        )
    frame = np.stack(rows).reshape(height, width, 3).copy()
    return (
        ImageFacts(
            width=width,
            height=height,
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
        ),
        frame,
    )


def decode_video(path: Path) -> DecodedVideo:
    """Decode every frame with the same pinned FFmpeg distribution."""
    reader = imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="rgb24",
        output_params=["-vsync", "0"],
    )
    metadata = next(reader)
    size = metadata.get("size") or metadata.get("source_size")
    if not size or len(size) != 2:
        raise ValueError(f"FFmpeg did not report video dimensions: {path}")
    width, height = (int(value) for value in size)
    decoded: list[np.ndarray] = []
    for payload in reader:
        frame = np.frombuffer(payload, dtype=np.uint8)
        expected = width * height * 3
        if frame.size != expected:
            raise ValueError(f"decoded frame byte count differs: {path}")
        decoded.append(frame.reshape(height, width, 3).copy())
    if not decoded:
        raise ValueError(f"video has no decodable frames: {path}")
    codec = str(metadata.get("codec", "")).lower()
    pixel_format = str(metadata.get("pix_fmt", "")).lower()
    facts = VideoFacts(
        width=width,
        height=height,
        fps=float(metadata.get("fps", 0.0)),
        num_frames=len(decoded),
        codec=codec,
        pixel_format=pixel_format,
        duration_seconds=float(metadata.get("duration", 0.0)),
        sha256=_sha256_file(path),
        size=path.stat().st_size,
    )
    return DecodedVideo(facts=facts, frames=np.stack(decoded))


def _codec_distance(observed: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    if observed.shape != expected.shape:
        raise ValueError("decoded/source frame shapes differ")
    difference = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
    return {
        "mae": round(float(difference.mean()), 6),
        "p99": round(float(np.percentile(difference, 99)), 6),
        "max": float(difference.max()),
    }


def validate_task_media(
    input_path: Path,
    target_path: Path,
    reference_path: Path,
    *,
    expected_input_frames: np.ndarray | None = None,
    expected_target_frames: np.ndarray | None = None,
    expected_reference_frame: np.ndarray | None = None,
) -> tuple[VideoFacts, VideoFacts, ImageFacts, dict[str, Any]]:
    """Validate the encoded contract and Task 470's input/target relationship."""
    input_video = decode_video(input_path)
    target_video = decode_video(target_path)
    reference_facts, reference_frame = decode_png(reference_path)
    expected_target_count = (
        len(expected_target_frames)
        if expected_target_frames is not None
        else target_video.facts.num_frames
    )
    if not 1 <= expected_target_count <= MAX_TARGET_FRAMES:
        raise ValueError("Task 470 Target frame count is outside the task contract")
    expected_contracts = (
        (input_video.facts, INPUT_WIDTH, INPUT_HEIGHT, HISTORY_FRAMES, "Input"),
        (
            target_video.facts,
            TARGET_WIDTH,
            TARGET_HEIGHT,
            expected_target_count,
            "Target",
        ),
    )
    for facts, width, height, frames, role in expected_contracts:
        if (
            facts.width != width
            or facts.height != height
            or facts.num_frames != frames
            or abs(facts.fps - FPS) > 1e-6
            or facts.codec not in {"h264", "avc1"}
            or not facts.pixel_format.startswith("yuv420p")
            or facts.duration_seconds <= 0
        ):
            raise ValueError(f"Task 470 {role} media contract differs: {facts}")

    if (reference_facts.width, reference_facts.height) != (
        SOURCE_WIDTH,
        SOURCE_HEIGHT,
    ):
        raise ValueError("Task 470 goal Reference geometry differs")
    goal_match = _codec_distance(reference_frame, target_video.frames[-1])
    # Target is H.264, so small edge noise is permitted relative to the
    # lossless achieved-goal Reference; a semantically different goal is not.
    if goal_match["mae"] > 3.0 or goal_match["p99"] > 16.0:
        raise ValueError("Task 470 goal Reference differs from Target's final frame")

    source_distances: dict[str, Any] = {}
    if expected_input_frames is not None:
        source_distances["input_vs_source"] = _codec_distance(
            input_video.frames, expected_input_frames
        )
    if expected_target_frames is not None:
        source_distances["target_vs_canonical_render"] = _codec_distance(
            target_video.frames, expected_target_frames
        )
    if expected_reference_frame is not None:
        source_distances["reference_vs_source"] = _codec_distance(
            reference_frame, expected_reference_frame
        )
        if not np.array_equal(reference_frame, expected_reference_frame):
            raise ValueError("Task 470 lossless goal Reference differs from source")
    for name, distance in source_distances.items():
        if distance["mae"] > 4.0 or distance["p99"] > 20.0:
            raise ValueError(f"Task 470 encoded media differs excessively: {name}")

    relationship = {
        "goal_reference_vs_target_final_distance": goal_match,
        **source_distances,
    }
    return input_video.facts, target_video.facts, reference_facts, relationship


__all__ = [
    "DecodedVideo",
    "ImageFacts",
    "VideoFacts",
    "decode_png",
    "decode_video",
    "validate_task_media",
    "write_png",
    "write_video",
]
