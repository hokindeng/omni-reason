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
    EXPECTED_HEIGHT,
    EXPECTED_TARGET_FRAMES,
    EXPECTED_WIDTH,
    INPUT_FPS,
    INPUT_SOURCE_INDICES,
    MAX_ANCHOR_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
    TARGET_FPS,
)
from .source import Candidate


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
    mean_absolute_rgb_error: float | None = None
    max_frame_mean_absolute_rgb_error: float | None = None
    mean_anchor_rgb_error: float | None = None
    max_anchor_frame_mean_absolute_rgb_error: float | None = None


def _frame_digest(frame: np.ndarray) -> str:
    packed = memoryview(np.ascontiguousarray(frame)).cast("B")
    return hashlib.sha256(packed).hexdigest()


def decode_source(path: Path, candidate: Candidate) -> tuple[np.ndarray, ...]:
    frames: list[np.ndarray] = []
    pts: list[int] = []
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(f"source must have exactly one video and no audio: {path}")
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError(f"source frame has no PTS: {path}")
            pts.append(frame.pts)
            frames.append(np.ascontiguousarray(frame.to_ndarray(format="rgb24")))
    if len(frames) != EXPECTED_TARGET_FRAMES:
        raise ValueError(f"source frame count mismatch: {path}")
    if any(
        frame.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH, 3) or frame.dtype != np.uint8
        for frame in frames
    ):
        raise ValueError(f"source geometry or pixel type mismatch: {path}")
    if not all(later > earlier for earlier, later in zip(pts, pts[1:])):
        raise ValueError(f"source PTS are not strictly increasing: {path}")
    observed = tuple(_frame_digest(frame) for frame in frames)
    if observed != candidate.frame_rgb_sha256:
        raise ValueError(f"source RGB frame identity mismatch: {candidate.source_id}")
    return tuple(frames)


def _ffmpeg_command(path: Path, fps: int) -> list[str]:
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
        f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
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
        str(fps),
        "-fps_mode",
        "cfr",
        "-video_track_timescale",
        "1000",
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


def encode_rgb_video(frames: tuple[np.ndarray, ...], path: Path, fps: int) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    process = subprocess.Popen(
        _ffmpeg_command(path, fps),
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
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed with exit {return_code}: "
            f"{stderr.decode('utf-8', errors='replace')}"
        )


def _decode_video(
    path: Path,
    expected_fps: int,
) -> tuple[VideoFacts, tuple[np.ndarray, ...]]:
    frames: list[str] = []
    arrays: list[np.ndarray] = []
    pts: list[int] = []
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(f"output must have exactly one video and no audio: {path}")
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None or Fraction(rate) != Fraction(expected_fps, 1):
            raise ValueError(f"output FPS mismatch: {path}: {rate}")
        if stream.time_base != Fraction(1, 1000):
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
                f"output is not browser-compatible H.264/yuv420p: "
                f"{path}: {codec}/{profile}/{pixel_format}"
            )
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError(f"output frame has no PTS: {path}")
            pts.append(frame.pts)
            array = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            if array.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH, 3):
                raise ValueError(f"output geometry mismatch: {path}")
            arrays.append(array)
            frames.append(_frame_digest(array))
    if not all(later > earlier for earlier, later in zip(pts, pts[1:])):
        raise ValueError(f"output PTS are not strictly increasing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return (
        VideoFacts(
            width=EXPECTED_WIDTH,
            height=EXPECTED_HEIGHT,
            fps=expected_fps,
            num_frames=len(frames),
            bytes=path.stat().st_size,
            sha256=digest.hexdigest(),
            frame_rgb_sha256=tuple(frames),
            codec=codec,
            profile=profile,
            pixel_format=pixel_format,
        ),
        tuple(arrays),
    )


def inspect_video(path: Path, expected_fps: int) -> VideoFacts:
    facts, _ = _decode_video(path, expected_fps)
    return facts


def _bind_source_frames(
    facts: VideoFacts,
    observed_frames: tuple[np.ndarray, ...],
    expected_frames: tuple[np.ndarray, ...],
    *,
    source_id: str,
    role: str,
) -> VideoFacts:
    if len(observed_frames) != len(expected_frames):
        raise ValueError(f"{role} frame count differs from source mapping: {source_id}")
    frame_errors = tuple(
        float(
            np.mean(
                np.abs(
                    observed.astype(np.int16, copy=False)
                    - expected.astype(np.int16, copy=False)
                ),
                dtype=np.float64,
            )
        )
        for observed, expected in zip(observed_frames, expected_frames)
    )
    mean_error = float(np.mean(frame_errors, dtype=np.float64))
    max_frame_error = max(frame_errors)
    if (
        mean_error > MAX_MEAN_ABSOLUTE_RGB_ERROR
        or max_frame_error > MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
    ):
        raise ValueError(
            f"{role} browser encoding exceeds the source RGB error policy: "
            f"{source_id}: mean={mean_error:.6f}, max_frame_mean={max_frame_error:.6f}"
        )
    return replace(
        facts,
        mean_absolute_rgb_error=mean_error,
        max_frame_mean_absolute_rgb_error=max_frame_error,
    )


def _bind_anchor_agreement(
    input_facts: VideoFacts,
    target_facts: VideoFacts,
    observed_input: tuple[np.ndarray, ...],
    observed_target: tuple[np.ndarray, ...],
    *,
    source_id: str,
) -> tuple[VideoFacts, VideoFacts]:
    target_anchors = tuple(observed_target[index] for index in INPUT_SOURCE_INDICES)
    frame_errors = tuple(
        float(
            np.mean(
                np.abs(
                    input_frame.astype(np.int16, copy=False)
                    - target_frame.astype(np.int16, copy=False)
                ),
                dtype=np.float64,
            )
        )
        for input_frame, target_frame in zip(observed_input, target_anchors)
    )
    mean_error = float(np.mean(frame_errors, dtype=np.float64))
    max_frame_error = max(frame_errors)
    if max_frame_error > MAX_ANCHOR_FRAME_MEAN_ABSOLUTE_RGB_ERROR:
        raise ValueError(
            f"input/target anchor agreement exceeds the RGB error policy: "
            f"{source_id}: mean={mean_error:.6f}, "
            f"max_frame_mean={max_frame_error:.6f}"
        )
    values = {
        "mean_anchor_rgb_error": mean_error,
        "max_anchor_frame_mean_absolute_rgb_error": max_frame_error,
    }
    return replace(input_facts, **values), replace(target_facts, **values)


def write_and_validate_pair(
    source_frames: tuple[np.ndarray, ...],
    candidate: Candidate,
    input_path: Path,
    target_path: Path,
) -> tuple[VideoFacts, VideoFacts]:
    input_frames = tuple(source_frames[index] for index in INPUT_SOURCE_INDICES)
    encode_rgb_video(input_frames, input_path, INPUT_FPS)
    encode_rgb_video(source_frames, target_path, TARGET_FPS)
    input_facts, observed_input = _decode_video(input_path, INPUT_FPS)
    target_facts, observed_target = _decode_video(target_path, TARGET_FPS)
    input_facts = _bind_source_frames(
        input_facts,
        observed_input,
        input_frames,
        source_id=candidate.source_id,
        role="input",
    )
    target_facts = _bind_source_frames(
        target_facts,
        observed_target,
        source_frames,
        source_id=candidate.source_id,
        role="target",
    )
    input_facts, target_facts = _bind_anchor_agreement(
        input_facts,
        target_facts,
        observed_input,
        observed_target,
        source_id=candidate.source_id,
    )
    return input_facts, target_facts


def validate_existing_pair(
    candidate: Candidate,
    source_frames: tuple[np.ndarray, ...],
    input_path: Path,
    target_path: Path,
) -> tuple[VideoFacts, VideoFacts]:
    input_facts, observed_input = _decode_video(input_path, INPUT_FPS)
    target_facts, observed_target = _decode_video(target_path, TARGET_FPS)
    input_frames = tuple(source_frames[index] for index in INPUT_SOURCE_INDICES)
    input_facts = _bind_source_frames(
        input_facts,
        observed_input,
        input_frames,
        source_id=candidate.source_id,
        role="input",
    )
    target_facts = _bind_source_frames(
        target_facts,
        observed_target,
        source_frames,
        source_id=candidate.source_id,
        role="target",
    )
    input_facts, target_facts = _bind_anchor_agreement(
        input_facts,
        target_facts,
        observed_input,
        observed_target,
        source_id=candidate.source_id,
    )
    return input_facts, target_facts
