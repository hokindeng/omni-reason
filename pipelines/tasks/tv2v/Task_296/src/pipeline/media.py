"""Exact-60 source decoding and deterministic sparse/full paired encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config
from .velocity import RenderStats, anchor_indices


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("Task 296 requires ffmpeg and ffprobe on PATH")
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if "libx264" not in result.stdout:
        raise RuntimeError("Task 296 requires an FFmpeg build with libx264")


def _parse_rate(value: str) -> float:
    if not value or value == "0/0":
        raise ValueError("video stream has no valid frame rate")
    return float(Fraction(value))


def probe_video(path: Path, *, require_no_audio: bool) -> dict[str, int | float]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    if require_no_audio and audios:
        raise ValueError(f"canonical Task 296 video must not contain audio: {path}")
    stream = videos[0]
    if stream.get("codec_name") != "h264" and require_no_audio:
        raise ValueError(f"canonical Task 296 video must use H.264: {path}")
    count_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frame_count = int(count_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"video has no exact decoded frame count: {path}") from error
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
        "num_frames": frame_count,
    }


def _read_exact(handle, byte_count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining:
        chunk = handle.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    body = b"".join(chunks)
    if len(body) != byte_count:
        raise RuntimeError(
            f"FFmpeg raw decode ended early: expected {byte_count} bytes, got {len(body)}"
        )
    return body


class RawDecoder:
    def __init__(
        self,
        path: Path,
        *,
        frame_count: int,
        start_frame: int | None = None,
        normalize_source_fps: bool = False,
    ):
        filters: list[str] = []
        if normalize_source_fps:
            filters.append(f"fps=fps={config.FPS}:round=down")
        if start_frame is not None:
            filters.extend(
                [
                    f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0"]
        if filters:
            command.extend(["-vf", ",".join(filters)])
        command.extend(
            [
                "-frames:v",
                str(frame_count),
                "-an",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )
        self.expected_frames = frame_count
        self.read_frames = 0
        self.frame_bytes = config.WIDTH * config.HEIGHT * 3
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self.process.stdout is None or self.process.stderr is None:
            self.process.kill()
            raise RuntimeError("failed to open FFmpeg raw decoder pipes")

    def __enter__(self) -> "RawDecoder":
        return self

    def read(self) -> np.ndarray:
        if self.read_frames >= self.expected_frames:
            raise StopIteration
        body = _read_exact(self.process.stdout, self.frame_bytes)
        self.read_frames += 1
        return np.frombuffer(body, dtype=np.uint8).reshape(config.HEIGHT, config.WIDTH, 3)

    def finish(self) -> None:
        if self.read_frames != self.expected_frames:
            raise RuntimeError(
                f"decoder returned {self.read_frames} frames, expected {self.expected_frames}"
            )
        if self.process.stdout.read(1):
            raise RuntimeError("FFmpeg decoded more than the requested Task 296 window")
        error_text = self.process.stderr.read().decode("utf-8", errors="replace")
        status = self.process.wait()
        if status != 0:
            raise RuntimeError(f"FFmpeg raw decode failed ({status}): {error_text.strip()}")

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                self.finish()
            elif self.process.poll() is None:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()
            self.process.stderr.close()


def decode_window(source_video: Path, *, start_frame: int, frame_count: int) -> Iterator[np.ndarray]:
    with RawDecoder(
        source_video,
        frame_count=frame_count,
        start_frame=start_frame,
        normalize_source_fps=True,
    ) as decoder:
        for _ in range(frame_count):
            yield decoder.read()


class H264Encoder:
    def __init__(self, path: Path, *, frame_count: int):
        self.path = Path(path)
        self.expected_frames = frame_count
        self.written = 0
        self.finished = False
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-video_size",
                f"{config.WIDTH}x{config.HEIGHT}",
                "-framerate",
                str(config.FPS),
                "-i",
                "pipe:0",
                "-map",
                "0:v:0",
                "-frames:v",
                str(frame_count),
                "-an",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-c:v",
                "libx264",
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
                str(config.FPS),
                "-keyint_min",
                str(config.FPS),
                "-sc_threshold",
                "0",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self.process.stdin is None or self.process.stderr is None:
            self.process.kill()
            raise RuntimeError("failed to open Task 296 encoder pipes")

    def write(self, frame: np.ndarray) -> None:
        if self.finished:
            raise RuntimeError("cannot write to a finished encoder")
        if frame.shape != (config.HEIGHT, config.WIDTH, 3) or frame.dtype != np.uint8:
            raise ValueError("encoder input has the wrong Task 296 geometry or dtype")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.written += 1

    def finish(self) -> None:
        if self.finished:
            return
        self.process.stdin.close()
        error_text = self.process.stderr.read().decode("utf-8", errors="replace")
        status = self.process.wait()
        self.process.stderr.close()
        self.finished = True
        if status != 0:
            raise RuntimeError(f"Task 296 encoding failed ({status}): {error_text.strip()}")
        if self.written != self.expected_frames:
            raise RuntimeError(
                f"encoder received {self.written} frames, expected {self.expected_frames}"
            )

    def abort(self) -> None:
        if self.finished:
            return
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.process.stderr is not None:
            self.process.stderr.close()
        self.finished = True


def render_window(
    source_video: Path,
    *,
    start_frame: int,
    frame_count: int,
    input_path: Path,
    target_path: Path,
) -> RenderStats:
    if not config.EXPECTED_WINDOW_LENGTH_RANGE[0] <= frame_count <= config.EXPECTED_WINDOW_LENGTH_RANGE[1]:
        raise ValueError("Task 296 source window is outside the frozen balanced length range")
    source_media = probe_video(source_video, require_no_audio=False)
    if source_media["width"] != config.WIDTH or source_media["height"] != config.HEIGHT:
        raise ValueError("source video does not have native 1920x1080 geometry")
    anchors = set(anchor_indices(frame_count))
    stats = RenderStats.for_frame_count(frame_count)
    input_encoder = H264Encoder(input_path, frame_count=frame_count)
    target_encoder = H264Encoder(target_path, frame_count=frame_count)
    retained_frame: np.ndarray | None = None
    try:
        for local_frame, source_frame in enumerate(
            decode_window(source_video, start_frame=start_frame, frame_count=frame_count)
        ):
            if local_frame in anchors:
                retained_frame = source_frame
            if retained_frame is None:
                raise RuntimeError("first sparse anchor is missing")
            input_encoder.write(retained_frame)
            target_encoder.write(source_frame)
        input_encoder.finish()
        target_encoder.finish()
    except BaseException:
        input_encoder.abort()
        target_encoder.abort()
        raise
    expected_media = {
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "fps": float(config.FPS),
        "num_frames": frame_count,
    }
    for path in (input_path, target_path):
        if probe_video(path, require_no_audio=True) != expected_media:
            raise RuntimeError(f"encoded media violates Task 296 contract: {path}")
    validate_target_source_relationship(
        source_video,
        target_path,
        start_frame=start_frame,
        frame_count=frame_count,
    )
    return stats


def _mean_absolute_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.abs(left.astype(np.int16) - right.astype(np.int16)).mean())


def validate_target_source_relationship(
    source_path: Path,
    target_path: Path,
    *,
    start_frame: int,
    frame_count: int,
) -> dict[str, float]:
    maximum_mae = 0.0
    total_mae = 0.0
    with ExitStack() as stack:
        source_decoder = stack.enter_context(
            RawDecoder(
                source_path,
                frame_count=frame_count,
                start_frame=start_frame,
                normalize_source_fps=True,
            )
        )
        target_decoder = stack.enter_context(RawDecoder(target_path, frame_count=frame_count))
        for _ in range(frame_count):
            difference = _mean_absolute_difference(source_decoder.read(), target_decoder.read())
            maximum_mae = max(maximum_mae, difference)
            total_mae += difference
    mean_mae = total_mae / frame_count
    if maximum_mae > config.MAX_TARGET_SOURCE_RGB_MAE:
        raise ValueError(
            "Target/source frame MAE exceeds "
            f"{config.MAX_TARGET_SOURCE_RGB_MAE}: {maximum_mae:.6f}"
        )
    return {
        "mean_target_source_rgb_mae": round(mean_mae, 6),
        "maximum_target_source_rgb_mae": round(maximum_mae, 6),
    }


def validate_sparse_relationship(
    input_path: Path,
    target_path: Path,
    *,
    frame_count: int,
) -> dict[str, int | float]:
    anchors = set(anchor_indices(frame_count))
    maximum_anchor_mae = 0.0
    maximum_hold_mae = 0.0
    changed_missing_target_positions = 0
    retained_input: np.ndarray | None = None
    retained_target: np.ndarray | None = None
    with ExitStack() as stack:
        input_decoder = stack.enter_context(RawDecoder(input_path, frame_count=frame_count))
        target_decoder = stack.enter_context(RawDecoder(target_path, frame_count=frame_count))
        for position in range(frame_count):
            input_frame = input_decoder.read()
            target_frame = target_decoder.read()
            if position in anchors:
                retained_input = input_frame.copy()
                retained_target = target_frame.copy()
                maximum_anchor_mae = max(
                    maximum_anchor_mae,
                    _mean_absolute_difference(input_frame, target_frame),
                )
            else:
                if retained_input is None or retained_target is None:
                    raise RuntimeError("missing retained anchor during relationship validation")
                maximum_hold_mae = max(
                    maximum_hold_mae,
                    _mean_absolute_difference(input_frame, retained_input),
                )
                if _mean_absolute_difference(target_frame, retained_target) > 1.0:
                    changed_missing_target_positions += 1
    if maximum_anchor_mae > config.MAX_ANCHOR_RGB_MAE:
        raise ValueError(
            f"Input/Target anchor MAE exceeds {config.MAX_ANCHOR_RGB_MAE}: "
            f"{maximum_anchor_mae:.6f}"
        )
    if maximum_hold_mae > config.MAX_HOLD_RGB_MAE:
        raise ValueError(
            f"Input repeated-hold MAE exceeds {config.MAX_HOLD_RGB_MAE}: "
            f"{maximum_hold_mae:.6f}"
        )
    return {
        "maximum_anchor_rgb_mae": round(maximum_anchor_mae, 6),
        "maximum_hold_rgb_mae": round(maximum_hold_mae, 6),
        "changed_missing_target_positions": changed_missing_target_positions,
    }
