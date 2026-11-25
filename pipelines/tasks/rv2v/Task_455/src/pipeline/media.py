"""Deterministic H.264 writing, decoding, and source-frame agreement checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import SOURCE_FPS


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    num_frames: int
    codec_name: str
    pixel_format: str
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_frames(frames: np.ndarray) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("video frames must have shape [time, height, width, 3]")
    if frames.dtype != np.uint8 or len(frames) == 0:
        raise ValueError("video frames must be non-empty uint8 RGB")
    if frames.shape[1] % 2 or frames.shape[2] % 2:
        raise ValueError("H.264 yuv420p requires even width and height")


def write_video(path: Path, frames: np.ndarray) -> None:
    _validate_frames(frames)
    height, width = frames.shape[1:3]
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=(width, height),
        fps=SOURCE_FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=[
            "-preset",
            "medium",
            "-threads",
            "1",
            "-bf",
            "0",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ],
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()


def read_video(path: Path) -> tuple[MediaInfo, np.ndarray]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    width, height = (int(value) for value in metadata["size"])
    frames = []
    try:
        for payload in reader:
            frame = np.frombuffer(payload, dtype=np.uint8)
            expected = width * height * 3
            if frame.size != expected:
                raise ValueError(f"decoded frame byte count mismatch: {path}")
            frames.append(frame.reshape(height, width, 3).copy())
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"video contains no decoded frames: {path}")
    info = MediaInfo(
        width=width,
        height=height,
        fps=float(metadata["fps"]),
        num_frames=len(frames),
        codec_name=str(metadata.get("codec") or ""),
        pixel_format=str(metadata.get("pix_fmt") or "").split("(", 1)[0],
        sha256=sha256_file(path),
    )
    return info, np.stack(frames)


def assert_media_contract(
    path: Path,
    *,
    expected_frames: np.ndarray,
    expected_width: int,
    expected_height: int,
) -> MediaInfo:
    info, decoded = read_video(path)
    if (
        info.width != expected_width
        or info.height != expected_height
        or info.fps != SOURCE_FPS
        or info.num_frames != len(expected_frames)
        or info.codec_name != "h264"
        or info.pixel_format != "yuv420p"
    ):
        raise ValueError(f"generated media contract mismatch: {path}")
    if decoded.shape != expected_frames.shape:
        raise ValueError(
            f"decoded media shape differs from expected source frames: {path}"
        )
    difference = np.abs(decoded.astype(np.int16) - expected_frames.astype(np.int16))
    mean_error = float(difference.mean())
    p99_error = float(np.percentile(difference, 99))
    if mean_error > 5.0 or p99_error > 35.0:
        raise ValueError(
            f"decoded media differs from source frames: mean={mean_error:.3f}, "
            f"p99={p99_error:.3f}, path={path}"
        )
    return info


def write_reference_image(path: Path, frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("Reference frame must be uint8 RGB [height, width, 3]")
    path.parent.mkdir(parents=True, exist_ok=False)
    Image.fromarray(frame).save(
        path,
        format="PNG",
        optimize=False,
        compress_level=9,
    )


def assert_reference_image(path: Path, *, expected_frame: np.ndarray) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError(f"Reference image is not a non-empty regular file: {path}")
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError(f"Reference image must be an RGB PNG: {path}")
        observed = np.asarray(image, dtype=np.uint8)
    if observed.shape != expected_frame.shape or not np.array_equal(
        observed, expected_frame
    ):
        raise ValueError(f"Reference image differs from the exact source goal frame: {path}")


def build_expected_frames(
    pixels, *, offset: int, boundary: int, goal_frame: int, target_end: int
):
    history = np.asarray(pixels[offset : offset + boundary], dtype=np.uint8)
    goal = np.asarray(pixels[offset + goal_frame], dtype=np.uint8)
    target = np.asarray(pixels[offset + boundary : offset + target_end], dtype=np.uint8)
    if len(history) != boundary or len(target) != target_end - boundary:
        raise ValueError("HDF5 cannot supply the complete source frame intervals")
    return (
        np.ascontiguousarray(history),
        np.ascontiguousarray(target),
        np.ascontiguousarray(goal),
    )
