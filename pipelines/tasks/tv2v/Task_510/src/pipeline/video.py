"""Frame-exact FFmpeg helpers for Task 510."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .config import FRAME_COUNT, MAX_OUTPUT_WIDTH


@dataclass(frozen=True)
class Probe:
    width: int
    height: int
    fps: Fraction
    frames: int
    codec: str
    pixel_format: str


def run(command: list[str], *, input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(command, input=input_bytes, capture_output=True, check=False)
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(error or "FFmpeg command failed")
    return result.stdout


def probe(path: Path) -> Probe:
    payload = json.loads(
        run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_read_frames,nb_frames,codec_name,pix_fmt",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError("media must contain exactly one video stream")
    stream = streams[0]
    frame_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    value = Probe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=Fraction(stream["avg_frame_rate"]),
        frames=int(frame_value),
        codec=str(stream.get("codec_name") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
    )
    if min(value.width, value.height, value.frames) <= 0 or value.fps <= 0:
        raise ValueError("invalid video properties")
    return value


def _fps_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_target(source: Path, output: Path, start_frame: int) -> Probe:
    source_info = probe(source)
    stop_frame = start_frame + FRAME_COUNT
    if start_frame < 0 or stop_frame > source_info.frames:
        raise ValueError("target source does not contain the requested 81-frame window")
    fps = _fps_text(source_info.fps)
    vf = (
        f"select=between(n\\,{start_frame}\\,{stop_frame - 1}),"
        f"setpts=N/({fps}*TB),scale=w='min({MAX_OUTPUT_WIDTH},iw)':h=-2:flags=lanczos,"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,format=yuv420p"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            vf,
            "-frames:v",
            str(FRAME_COUNT),
            "-r",
            fps,
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "1",
            "-keyint_min",
            "1",
            "-sc_threshold",
            "0",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            "-y",
            str(output),
        ]
    )
    result = probe(output)
    if result.frames != FRAME_COUNT or result.fps != source_info.fps:
        raise ValueError("normalized Target frame count or FPS mismatch")
    if result.codec != "h264" or result.pixel_format != "yuv420p":
        raise ValueError("normalized Target must be H.264/yuv420p")
    return result


def decode_yuv420(path: Path, info: Probe) -> np.ndarray:
    output = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frame_bytes = info.width * info.height * 3 // 2
    values = np.frombuffer(output, dtype=np.uint8)
    if values.size != info.frames * frame_bytes:
        raise ValueError("decoded YUV420 byte count mismatch")
    return values.reshape(info.frames, frame_bytes).copy()


def decode_donor_frames(
    source: Path,
    *,
    start_frame: int,
    frame_count: int,
    width: int,
    height: int,
) -> np.ndarray:
    source_info = probe(source)
    if frame_count <= 0 or start_frame < 0 or start_frame + frame_count > source_info.frames:
        raise ValueError("donor source does not contain the requested frame interval")
    vf = (
        f"select=between(n\\,{start_frame}\\,{start_frame + frame_count - 1}),"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    )
    output = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            vf,
            "-frames:v",
            str(frame_count),
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frame_bytes = width * height * 3 // 2
    values = np.frombuffer(output, dtype=np.uint8)
    if values.size != frame_count * frame_bytes:
        raise ValueError("decoded donor-frame byte count mismatch")
    return values.reshape(frame_count, frame_bytes).copy()


def encode_yuv420(frames: np.ndarray, output: Path, info: Probe) -> Probe:
    if frames.shape != (FRAME_COUNT, info.width * info.height * 3 // 2):
        raise ValueError("Input raw-frame buffer has the wrong shape")
    fps = _fps_text(info.fps)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s:v",
            f"{info.width}x{info.height}",
            "-r",
            fps,
            "-i",
            "-",
            "-an",
            "-frames:v",
            str(FRAME_COUNT),
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "1",
            "-keyint_min",
            "1",
            "-sc_threshold",
            "0",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            "-y",
            str(output),
        ],
        input_bytes=frames.tobytes(),
    )
    result = probe(output)
    if (
        result.width != info.width
        or result.height != info.height
        or result.fps != info.fps
        or result.frames != FRAME_COUNT
        or result.codec != "h264"
        or result.pixel_format != "yuv420p"
    ):
        raise ValueError("encoded Input media properties mismatch")
    return result


def luma_mad(left: np.ndarray, right: np.ndarray, width: int, height: int) -> float:
    luma_bytes = width * height
    if left.size < luma_bytes or right.size < luma_bytes:
        raise ValueError("frame buffer is too short for luma comparison")
    delta = np.abs(left[:luma_bytes].astype(np.int16) - right[:luma_bytes].astype(np.int16))
    return float(delta.mean())
