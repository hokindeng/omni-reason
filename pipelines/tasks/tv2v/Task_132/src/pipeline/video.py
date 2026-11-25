from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    FPS,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
)


@dataclass(frozen=True)
class VideoFacts:
    bytes: int
    sha256: str
    width: int
    height: int
    fps: float
    num_frames: int
    mean_source_rgb_error: float
    max_frame_source_rgb_error: float


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def padded_geometry(width: int, height: int) -> tuple[int, int]:
    return width + width % 2, height + height % 2


def pad_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    pad_bottom = height % 2
    pad_right = width % 2
    if not pad_bottom and not pad_right:
        return frame
    return cv2.copyMakeBorder(
        frame,
        0,
        pad_bottom,
        0,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def encode_video(frames: tuple[np.ndarray, ...], destination: Path) -> None:
    if not frames:
        raise ValueError("cannot encode an empty frame sequence")
    padded = tuple(pad_frame(frame) for frame in frames)
    height, width = padded[0].shape[:2]
    if any(frame.shape != (height, width, 3) for frame in padded):
        raise ValueError("source frames do not share one padded geometry")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-preset",
        "medium",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-bf",
        "0",
        "-g",
        str(len(padded)),
        "-keyint_min",
        str(len(padded)),
        "-sc_threshold",
        "0",
        "-flags",
        "+bitexact",
        "-fflags",
        "+bitexact",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "10000",
        str(destination),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in padded:
            process.stdin.write(frame.tobytes(order="C"))
        process.stdin.close()
        return_code = process.wait()
        assert process.stderr is not None
        stderr = process.stderr.read().decode("utf-8", errors="replace")
    except Exception:
        process.kill()
        process.wait()
        destination.unlink(missing_ok=True)
        raise
    if return_code != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {stderr.strip()}")


def validate_video(
    path: Path,
    source_frames: tuple[np.ndarray, ...],
) -> VideoFacts:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"missing or empty video: {path}")
    expected_frames = tuple(pad_frame(frame) for frame in source_frames)
    expected_height, expected_width = expected_frames[0].shape[:2]
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    declared_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    errors: list[float] = []
    decoded_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if decoded_count >= len(expected_frames):
            capture.release()
            raise ValueError(f"video has more frames than its source sequence: {path}")
        if frame.shape != expected_frames[decoded_count].shape:
            capture.release()
            raise ValueError(f"decoded frame geometry mismatch: {path}")
        difference = np.abs(
            frame.astype(np.int16) - expected_frames[decoded_count].astype(np.int16)
        )
        errors.append(float(difference.mean()))
        decoded_count += 1
    capture.release()
    if (
        width != expected_width
        or height != expected_height
        or abs(fps - FPS) > 0.01
        or declared_count != len(expected_frames)
        or decoded_count != len(expected_frames)
    ):
        raise ValueError(f"video media facts differ from the Task 132 contract: {path}")
    mean_error = float(sum(errors) / len(errors))
    max_error = max(errors)
    if (
        mean_error > MAX_MEAN_ABSOLUTE_RGB_ERROR
        or max_error > MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
    ):
        raise ValueError(
            f"video source-relative RGB error exceeds Task 132 limits: "
            f"mean={mean_error:.6f}, max={max_error:.6f}"
        )
    return VideoFacts(
        bytes=path.stat().st_size,
        sha256=file_sha256(path),
        width=width,
        height=height,
        fps=fps,
        num_frames=decoded_count,
        mean_source_rgb_error=mean_error,
        max_frame_source_rgb_error=max_error,
    )


def write_and_validate_pair(
    hazy_frames: tuple[np.ndarray, ...],
    gt_frames: tuple[np.ndarray, ...],
    input_video: Path,
    target_video: Path,
) -> tuple[VideoFacts, VideoFacts]:
    if len(hazy_frames) != len(gt_frames) or not hazy_frames:
        raise ValueError("hazy/GT frame counts are empty or unequal")
    if any(
        hazy.shape != clear.shape
        for hazy, clear in zip(hazy_frames, gt_frames)
    ):
        raise ValueError("hazy/GT frame geometries are not aligned")
    encode_video(hazy_frames, input_video)
    encode_video(gt_frames, target_video)
    input_facts = validate_video(input_video, hazy_frames)
    target_facts = validate_video(target_video, gt_frames)
    if (
        input_facts.width != target_facts.width
        or input_facts.height != target_facts.height
        or input_facts.fps != target_facts.fps
        or input_facts.num_frames != target_facts.num_frames
    ):
        raise ValueError("finished Input/Target videos are not frame aligned")
    return input_facts, target_facts


def validate_existing_pair(
    destination: Path,
    hazy_frames: tuple[np.ndarray, ...],
    gt_frames: tuple[np.ndarray, ...],
) -> tuple[VideoFacts, VideoFacts]:
    return (
        validate_video(destination / "input_video.mp4", hazy_frames),
        validate_video(destination / "target_video.mp4", gt_frames),
    )
