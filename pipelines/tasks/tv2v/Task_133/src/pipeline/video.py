from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    CANONICAL_CODEC,
    CANONICAL_PIXEL_FORMAT,
    CANONICAL_PROFILE,
    MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR,
    MAX_MEAN_ABSOLUTE_RGB_ERROR,
    OUTPUT_FPS,
    OUTPUT_FRAMES,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    VIDEO_CRF,
)
from .source import Candidate

PTS_RE = re.compile(
    r"demuxer -> .*type:video .*pkt_pts:(-?[0-9]+) .*duration:([0-9]+)"
)


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    bytes: int
    sha256: str
    frame_bgr_sha256: tuple[str, ...]
    codec: str
    profile: str
    pixel_format: str
    mean_absolute_rgb_error: float
    max_frame_mean_absolute_rgb_error: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_digest(frame: np.ndarray) -> str:
    return hashlib.sha256(
        memoryview(np.ascontiguousarray(frame)).cast("B")
    ).hexdigest()


def decode_selected_source_frames(
    candidate: Candidate,
) -> tuple[np.ndarray, ...]:
    if candidate.video_path.stat().st_size != candidate.expected_video_bytes:
        raise ValueError(
            f"source video byte count differs: {candidate.source_id}"
        )
    capture = cv2.VideoCapture(str(candidate.video_path))
    if not capture.isOpened():
        raise ValueError(f"source video unreadable: {candidate.video_path}")
    try:
        header_count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if header_count != candidate.native_frame_count:
            raise ValueError(
                f"source frame count differs: {candidate.source_id}: "
                f"{header_count} != {candidate.native_frame_count}"
            )
        first_index = candidate.native_frame_indices[0]
        if first_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first_index)
        current = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if current > first_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
        selected = set(candidate.native_frame_indices)
        last_index = candidate.native_frame_indices[-1]
        frames: list[np.ndarray] = []
        while current <= last_index:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(
                    f"source decode ended early: {candidate.source_id}@{current}"
                )
            if current in selected:
                frames.append(np.ascontiguousarray(frame))
            current += 1
        if len(frames) != OUTPUT_FRAMES:
            raise ValueError(
                f"selected source frame count differs: {candidate.source_window_id}"
            )
        height, width = frames[0].shape[:2]
        if (
            width != candidate.expected_width
            or height != candidate.expected_height
        ):
            raise ValueError(
                f"source geometry differs: {candidate.source_id}: "
                f"{width}x{height} != "
                f"{candidate.expected_width}x{candidate.expected_height}"
            )
        if any(
            frame.shape != (height, width, 3) or frame.dtype != np.uint8
            for frame in frames
        ):
            raise ValueError(
                f"source frame geometry/type differs: {candidate.source_window_id}"
            )
        return tuple(frames)
    finally:
        capture.release()


def _ffmpeg_command(path: Path) -> list[str]:
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
        "-framerate",
        str(OUTPUT_FPS),
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high444",
        "-pix_fmt",
        CANONICAL_PIXEL_FORMAT,
        "-crf",
        str(VIDEO_CRF),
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
        str(OUTPUT_FPS),
        "-fps_mode",
        "cfr",
        "-video_track_timescale",
        "1000",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-n",
        str(path),
    ]


def encode_video(frames: tuple[np.ndarray, ...], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    if len(frames) != OUTPUT_FRAMES:
        raise ValueError("encoded video must contain exactly 60 frames")
    process = subprocess.Popen(
        _ffmpeg_command(path),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in frames:
            if (
                frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
                or frame.dtype != np.uint8
            ):
                raise ValueError("encoded frame geometry/type differs")
            process.stdin.write(
                memoryview(np.ascontiguousarray(frame)).cast("B")
            )
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed with exit {return_code}: "
            f"{stderr.decode('utf-8', errors='replace')}"
        )


def _packet_probe(path: Path) -> tuple[str, tuple[int, ...]]:
    completed = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "debug",
            "-debug_ts",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise ValueError(f"output packet probe failed: {path}")
    pts: list[int] = []
    for line in completed.stderr.splitlines():
        if "demuxer ->" not in line or "type:video" not in line:
            continue
        match = PTS_RE.search(line)
        if match:
            pts.append(int(match.group(1)))
    if (
        len(pts) != OUTPUT_FRAMES
        or any(
            pts[index + 1] <= pts[index]
            for index in range(len(pts) - 1)
        )
    ):
        raise ValueError(f"output packet PTS/count differs: {path}")
    if re.search(r"Stream #.*Audio:", completed.stderr):
        raise ValueError(f"output unexpectedly contains audio: {path}")
    if (
        f"Video: {CANONICAL_CODEC} ({CANONICAL_PROFILE})"
        not in completed.stderr
        or CANONICAL_PIXEL_FORMAT not in completed.stderr
    ):
        raise ValueError(f"output codec/profile/pixel format differs: {path}")
    return completed.stderr, tuple(pts)


def _decode_video(
    path: Path,
) -> tuple[VideoFacts, tuple[np.ndarray, ...]]:
    _packet_probe(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"output video unreadable: {path}")
    frames: list[np.ndarray] = []
    try:
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(np.ascontiguousarray(frame))
    finally:
        capture.release()
    if (
        width != OUTPUT_WIDTH
        or height != OUTPUT_HEIGHT
        or abs(fps - OUTPUT_FPS) > 0.001
        or len(frames) != OUTPUT_FRAMES
    ):
        raise ValueError(f"output media facts differ: {path}")
    facts = VideoFacts(
        width=width,
        height=height,
        fps=fps,
        num_frames=len(frames),
        bytes=path.stat().st_size,
        sha256=_sha256(path),
        frame_bgr_sha256=tuple(_frame_digest(frame) for frame in frames),
        codec=CANONICAL_CODEC,
        profile=CANONICAL_PROFILE,
        pixel_format=CANONICAL_PIXEL_FORMAT,
        mean_absolute_rgb_error=0.0,
        max_frame_mean_absolute_rgb_error=0.0,
    )
    return facts, tuple(frames)


def _bind_reference(
    facts: VideoFacts,
    observed: tuple[np.ndarray, ...],
    reference: tuple[np.ndarray, ...],
    *,
    label: str,
) -> VideoFacts:
    if len(observed) != len(reference):
        raise ValueError(f"{label} decoded/reference frame counts differ")
    frame_errors = tuple(
        float(
            np.mean(
                np.abs(
                    actual.astype(np.int16)
                    - expected.astype(np.int16)
                ),
                dtype=np.float64,
            )
        )
        for actual, expected in zip(observed, reference)
    )
    mean_error = float(np.mean(frame_errors, dtype=np.float64))
    max_error = max(frame_errors)
    if (
        mean_error > MAX_MEAN_ABSOLUTE_RGB_ERROR
        or max_error > MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR
    ):
        raise ValueError(
            f"{label} codec error exceeds policy: "
            f"mean={mean_error:.6f}, max_frame={max_error:.6f}"
        )
    return replace(
        facts,
        mean_absolute_rgb_error=mean_error,
        max_frame_mean_absolute_rgb_error=max_error,
    )


def write_and_validate_pair(
    input_frames: tuple[np.ndarray, ...],
    target_frames: tuple[np.ndarray, ...],
    input_path: Path,
    target_path: Path,
) -> tuple[VideoFacts, VideoFacts]:
    encode_video(input_frames, input_path)
    encode_video(target_frames, target_path)
    input_facts, observed_input = _decode_video(input_path)
    target_facts, observed_target = _decode_video(target_path)
    return (
        _bind_reference(
            input_facts,
            observed_input,
            input_frames,
            label="input",
        ),
        _bind_reference(
            target_facts,
            observed_target,
            target_frames,
            label="target",
        ),
    )


def validate_existing_pair(
    input_frames: tuple[np.ndarray, ...],
    target_frames: tuple[np.ndarray, ...],
    input_path: Path,
    target_path: Path,
) -> tuple[VideoFacts, VideoFacts]:
    input_facts, observed_input = _decode_video(input_path)
    target_facts, observed_target = _decode_video(target_path)
    return (
        _bind_reference(
            input_facts,
            observed_input,
            input_frames,
            label="existing input",
        ),
        _bind_reference(
            target_facts,
            observed_target,
            target_frames,
            label="existing target",
        ),
    )
