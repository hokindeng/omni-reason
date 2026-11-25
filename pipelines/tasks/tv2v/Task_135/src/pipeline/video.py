"""Deterministic browser-video encoding and source-frame binding for Task 135."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

from .config import (
    CANONICAL_CODEC,
    CANONICAL_PIXEL_FORMAT,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
    PRESENTATION_FPS,
    VIDEO_TRACK_TIMESCALE,
    WINDOW_FRAMES,
)


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: int
    num_frames: int
    bytes: int
    sha256: str
    frame_rgb_sha256: tuple[str, ...]
    codec: str
    profile: str
    pixel_format: str
    mean_absolute_rgb_error: float
    max_frame_mean_absolute_rgb_error: float


def _frame_digest(frame: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(frame)).cast("B")).hexdigest()


def _validate_source_frames(frames: tuple[np.ndarray, ...]) -> tuple[int, int]:
    if len(frames) != WINDOW_FRAMES:
        raise ValueError(f"source window must contain {WINDOW_FRAMES} frames")
    first = frames[0]
    if (
        not isinstance(first, np.ndarray)
        or first.dtype != np.uint8
        or first.ndim != 3
        or first.shape[2] != 3
    ):
        raise ValueError("source frame must be HxWx3 uint8 RGB")
    height, width = first.shape[:2]
    if height < 8 or width < 8 or height % 2 or width % 2:
        raise ValueError("source geometry must be even and at least 8x8")
    if any(
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.shape != first.shape
        for frame in frames
    ):
        raise ValueError("source frame geometry or pixel type changes")
    return width, height


def _ffmpeg_command(path: Path, *, width: int, height: int) -> list[str]:
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(PRESENTATION_FPS),
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        CANONICAL_PIXEL_FORMAT,
        "-profile:v",
        "high",
        "-crf",
        "10",
        "-preset",
        "medium",
        "-threads",
        "1",
        "-bf",
        "0",
        "-g",
        "10000",
        "-keyint_min",
        "10000",
        "-sc_threshold",
        "0",
        "-r",
        str(PRESENTATION_FPS),
        "-fps_mode",
        "cfr",
        "-video_track_timescale",
        str(VIDEO_TRACK_TIMESCALE),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(path),
    ]


def encode_rgb_video(frames: tuple[np.ndarray, ...], path: Path) -> None:
    width, height = _validate_source_frames(frames)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    process = subprocess.Popen(
        _ffmpeg_command(path, width=width, height=height),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if process.stderr is not None:
            process.stderr.close()
    except Exception:
        process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()
        raise
    if return_code != 0:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed with exit {return_code}: "
            f"{stderr.decode('utf-8', errors='replace')}"
        )


def _validate_faststart(path: Path) -> None:
    """Require the MP4 metadata box before media data for browser startup."""
    boxes: list[bytes] = []
    file_size = path.stat().st_size
    with path.open("rb") as source:
        offset = 0
        while offset < file_size:
            source.seek(offset)
            header = source.read(8)
            if len(header) != 8:
                raise ValueError(f"truncated MP4 box header: {path}")
            size = int.from_bytes(header[:4], "big")
            box_type = header[4:]
            header_size = 8
            if size == 1:
                extended = source.read(8)
                if len(extended) != 8:
                    raise ValueError(f"truncated extended MP4 box: {path}")
                size = int.from_bytes(extended, "big")
                header_size = 16
            elif size == 0:
                size = file_size - offset
            if size < header_size or offset + size > file_size:
                raise ValueError(f"invalid MP4 box size: {path}")
            boxes.append(box_type)
            offset += size
    if b"ftyp" not in boxes or b"moov" not in boxes or b"mdat" not in boxes:
        raise ValueError(f"output lacks required MP4 boxes: {path}")
    if boxes.index(b"moov") > boxes.index(b"mdat"):
        raise ValueError(f"output is not faststart MP4: {path}")


def _decode_video(path: Path) -> tuple[VideoFacts, tuple[np.ndarray, ...]]:
    _validate_faststart(path)
    arrays: list[np.ndarray] = []
    frame_hashes: list[str] = []
    pts: list[int] = []
    codec = ""
    profile = ""
    pixel_format = ""
    width = 0
    height = 0
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(f"output must have exactly one video and no audio: {path}")
        stream = container.streams.video[0]
        if stream.average_rate is None or Fraction(stream.average_rate) != Fraction(
            PRESENTATION_FPS, 1
        ):
            raise ValueError(f"output FPS mismatch: {path}: {stream.average_rate}")
        if stream.time_base != Fraction(1, VIDEO_TRACK_TIMESCALE):
            raise ValueError(f"output time base mismatch: {path}: {stream.time_base}")
        codec = str(stream.codec_context.name or "")
        profile = str(stream.profile or "")
        pixel_format = str(stream.codec_context.pix_fmt or "")
        if (
            codec != CANONICAL_CODEC
            or profile != "High"
            or pixel_format != CANONICAL_PIXEL_FORMAT
        ):
            raise ValueError(
                "output is not browser-compatible H.264/yuv420p: "
                f"{path}: {codec}/{profile}/{pixel_format}"
            )
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError(f"output frame has no PTS: {path}")
            pts.append(frame.pts)
            array = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            if not arrays:
                height, width = array.shape[:2]
            if array.shape != (height, width, 3):
                raise ValueError(f"output geometry changes: {path}")
            arrays.append(array)
            frame_hashes.append(_frame_digest(array))
    if len(arrays) != WINDOW_FRAMES:
        raise ValueError(f"output frame count must equal {WINDOW_FRAMES}: {path}")
    expected_step = VIDEO_TRACK_TIMESCALE // PRESENTATION_FPS
    expected_pts = list(range(0, WINDOW_FRAMES * expected_step, expected_step))
    if pts != expected_pts:
        raise ValueError(f"output PTS do not match the canonical cadence: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return (
        VideoFacts(
            width=width,
            height=height,
            fps=PRESENTATION_FPS,
            num_frames=len(arrays),
            bytes=path.stat().st_size,
            sha256=digest.hexdigest(),
            frame_rgb_sha256=tuple(frame_hashes),
            codec=codec,
            profile=profile,
            pixel_format=pixel_format,
            mean_absolute_rgb_error=0.0,
            max_frame_mean_absolute_rgb_error=0.0,
        ),
        tuple(arrays),
    )


def _bind_source_frames(
    facts: VideoFacts,
    observed: tuple[np.ndarray, ...],
    expected: tuple[np.ndarray, ...],
    *,
    role: str,
) -> VideoFacts:
    if len(observed) != len(expected):
        raise ValueError(f"{role} encoded frame count differs from source")
    frame_errors = tuple(
        float(
            np.mean(
                np.abs(
                    actual.astype(np.int16, copy=False)
                    - source.astype(np.int16, copy=False)
                ),
                dtype=np.float64,
            )
        )
        for actual, source in zip(observed, expected)
    )
    mean_error = float(np.mean(frame_errors, dtype=np.float64))
    maximum = max(frame_errors)
    if (
        mean_error > MAX_MEAN_ABSOLUTE_RGB_ERROR
        or maximum > MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
    ):
        raise ValueError(
            f"{role} encoding exceeds source RGB error policy: "
            f"mean={mean_error:.6f}, max_frame_mean={maximum:.6f}"
        )
    return replace(
        facts,
        mean_absolute_rgb_error=mean_error,
        max_frame_mean_absolute_rgb_error=maximum,
    )


def validate_existing_video(
    path: Path,
    source_frames: tuple[np.ndarray, ...],
    *,
    role: str,
) -> VideoFacts:
    expected_width, expected_height = _validate_source_frames(source_frames)
    facts, decoded = _decode_video(path)
    if facts.width != expected_width or facts.height != expected_height:
        raise ValueError(f"{role} output geometry differs from source")
    return _bind_source_frames(facts, decoded, source_frames, role=role)


def write_and_validate_pair(
    input_frames: tuple[np.ndarray, ...],
    target_frames: tuple[np.ndarray, ...],
    input_path: Path,
    target_path: Path,
) -> tuple[VideoFacts, VideoFacts]:
    input_geometry = _validate_source_frames(input_frames)
    target_geometry = _validate_source_frames(target_frames)
    if input_geometry != target_geometry:
        raise ValueError("input and target source geometry differs")
    if all(
        np.array_equal(input_frame, target_frame)
        for input_frame, target_frame in zip(input_frames, target_frames)
    ):
        raise ValueError("input and target source windows are identical")
    encode_rgb_video(input_frames, input_path)
    encode_rgb_video(target_frames, target_path)
    return (
        validate_existing_video(input_path, input_frames, role="input"),
        validate_existing_video(target_path, target_frames, role="target"),
    )
