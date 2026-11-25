"""Exact-60 source decoding and deterministic paired H.264 encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config
from .render import WindowRenderStats, render_frame


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("Task_171 requires ffmpeg and ffprobe on PATH")
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if "libx264" not in result.stdout:
        raise RuntimeError("Task_171 requires an FFmpeg build with the libx264 encoder")


def _parse_rate(value: str) -> float:
    if not value or value == "0/0":
        raise ValueError("video stream has no valid frame rate")
    return float(Fraction(value))


def probe_video(path: Path, *, require_no_audio: bool) -> dict[str, int | float]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-show_entries",
        (
            "stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
            "r_frame_rate,nb_frames,nb_read_frames"
        ),
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(
        command,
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
        raise ValueError(f"canonical Task_171 video must not contain audio: {path}")
    stream = videos[0]
    count_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frame_count = int(count_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"video has no exact decoded frame count: {path}") from error
    rate_value = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_rate(rate_value),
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


def decode_window(source_video: Path, *, start_frame: int) -> Iterator[np.ndarray]:
    end_frame = start_frame + config.WINDOW_FRAMES
    filter_graph = (
        f"fps=fps={config.FPS}:round=down,"
        f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS"
    )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-vf",
        filter_graph,
        "-frames:v",
        str(config.WINDOW_FRAMES),
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise RuntimeError("failed to open FFmpeg raw decoder pipes")
    frame_bytes = config.WIDTH * config.HEIGHT * 3
    completed = False
    try:
        for _ in range(config.WINDOW_FRAMES):
            body = _read_exact(process.stdout, frame_bytes)
            yield np.frombuffer(body, dtype=np.uint8).reshape(
                config.HEIGHT, config.WIDTH, 3
            )
        if process.stdout.read(1):
            raise RuntimeError("FFmpeg decoded more than the frozen 120-frame window")
        error_text = process.stderr.read().decode("utf-8", errors="replace")
        status = process.wait()
        if status != 0:
            raise RuntimeError(f"FFmpeg raw decode failed ({status}): {error_text.strip()}")
        completed = True
    finally:
        if not completed and process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()


class H264Encoder:
    def __init__(self, path: Path):
        self.path = Path(path)
        command = [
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
            str(config.WINDOW_FRAMES),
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
            "18",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-g",
            str(config.FPS),
            "-keyint_min",
            str(config.FPS),
            "-sc_threshold",
            "0",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        if self.process.stdin is None or self.process.stderr is None:
            self.process.kill()
            raise RuntimeError("failed to open deterministic H.264 encoder pipes")
        self.frame_count = 0
        self.finished = False

    def write(self, frame: np.ndarray) -> None:
        if self.finished:
            raise RuntimeError("cannot write to a finished H.264 encoder")
        if frame.shape != (config.HEIGHT, config.WIDTH, 3) or frame.dtype != np.uint8:
            raise ValueError("H.264 input frame has the wrong Task_171 geometry or dtype")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frame_count += 1

    def finish(self) -> None:
        if self.finished:
            return
        self.process.stdin.close()
        error_text = self.process.stderr.read().decode("utf-8", errors="replace")
        status = self.process.wait()
        self.process.stderr.close()
        self.finished = True
        if status != 0:
            raise RuntimeError(
                f"deterministic H.264 encoding failed ({status}): {error_text.strip()}"
            )
        if self.frame_count != config.WINDOW_FRAMES:
            raise RuntimeError(
                f"encoder received {self.frame_count} frames, expected {config.WINDOW_FRAMES}"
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
    keypoints: np.ndarray,
    *,
    start_frame: int,
    input_path: Path,
    target_path: Path,
) -> WindowRenderStats:
    if keypoints.shape != (config.WINDOW_FRAMES, 17, 3):
        raise ValueError("render_window requires one complete 120-frame COCO-17 annotation")
    source_media = probe_video(source_video, require_no_audio=False)
    if source_media["width"] != config.WIDTH or source_media["height"] != config.HEIGHT:
        raise ValueError("source video does not have the frozen native 1920x1080 geometry")
    input_encoder = H264Encoder(input_path)
    target_encoder = H264Encoder(target_path)
    aggregate = WindowRenderStats()
    try:
        for frame_index, source_frame in enumerate(
            decode_window(source_video, start_frame=start_frame)
        ):
            target_frame, _, frame_stats = render_frame(
                source_frame, keypoints[frame_index]
            )
            input_encoder.write(source_frame)
            target_encoder.write(target_frame)
            aggregate = aggregate.add(frame_stats)
        input_encoder.finish()
        target_encoder.finish()
    except BaseException:
        input_encoder.abort()
        target_encoder.abort()
        raise
    for path in (input_path, target_path):
        media = probe_video(path, require_no_audio=True)
        if media != {
            "width": config.WIDTH,
            "height": config.HEIGHT,
            "fps": float(config.FPS),
            "num_frames": config.WINDOW_FRAMES,
        }:
            raise RuntimeError(f"encoded media violates the frozen Task_171 contract: {path}")
    expected_slots = config.WINDOW_FRAMES * 17
    if aggregate.drawable_joints + aggregate.omitted_joints != expected_slots:
        raise RuntimeError("window render statistics do not cover every COCO joint slot")
    return aggregate
