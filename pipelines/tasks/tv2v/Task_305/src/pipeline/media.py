"""Deterministic RGB loading, mini-map rendering, and MP4 validation."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import DEFAULT_CONFIG, PipelineConfig
from .trajectory import MapTrajectory, MapViewport


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    codec_name: str
    pixel_format: str
    color_range: str
    color_space: str
    video_streams: int
    audio_streams: int
    data_streams: int

    def media_dict(self, file_name: str) -> dict[str, Any]:
        return {
            "file": file_name,
            "width": self.width,
            "height": self.height,
            "fps": int(self.fps) if self.fps.is_integer() else round(self.fps, 6),
            "num_frames": self.num_frames,
        }


def _executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"required executable is unavailable: {name}")
    return path


def load_rgb_frames(
    paths: Sequence[Path],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> list[np.ndarray]:
    if len(paths) != config.frames_per_sample:
        raise ValueError("Task 305 must load exactly 60 source frames")
    frames: list[np.ndarray] = []
    expected_size: tuple[int, int] | None = None
    for path in paths:
        with Image.open(path) as image:
            image.load()
            rgb = image.convert("RGB")
            if expected_size is None:
                expected_size = rgb.size
            elif rgb.size != expected_size:
                raise ValueError("source frames do not share one geometry")
            frame = np.asarray(rgb, dtype=np.uint8).copy()
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("decoded source frame is not RGB")
        frames.append(frame)
    if expected_size is None:
        raise ValueError("source frame list is empty")
    width, height = expected_size
    if width % 2 or height % 2:
        raise ValueError("Task 305 yuv420p output requires even source dimensions")
    if width < config.minimum_frame_width or height < config.minimum_frame_height:
        raise ValueError(
            "source frame is too small for the fixed 128px map and 16px margins"
        )
    return frames


def panel_rectangle(
    width: int,
    height: int,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[int, int, int, int]:
    x = width - config.panel_margin - config.panel_size
    y = height - config.panel_margin - config.panel_size
    if x < config.panel_margin or y < config.panel_margin:
        raise ValueError("frame geometry cannot contain the frozen mini-map")
    values = (x, y, config.panel_size, config.panel_size)
    if any(item % 2 for item in values):
        raise ValueError("mini-map support must align to yuv420 chroma blocks")
    return values


def _integer_point(value: np.ndarray) -> tuple[int, int]:
    return int(np.rint(value[0])), int(np.rint(value[1]))


def _draw_heading_arrow(
    draw: ImageDraw.ImageDraw,
    current: np.ndarray,
    heading: np.ndarray,
    *,
    config: PipelineConfig,
) -> None:
    direction = np.asarray([heading[0], -heading[1]], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("map heading cannot be rendered")
    direction /= norm
    perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    tip = current + direction * config.heading_arrow_length
    base = tip - direction * config.heading_arrow_head_length
    left = base + perpendicular * config.heading_arrow_head_half_width
    right = base - perpendicular * config.heading_arrow_head_half_width
    draw.line(
        [_integer_point(current), _integer_point(base)],
        fill=config.heading_arrow_rgb,
        width=config.path_width,
    )
    draw.polygon(
        [_integer_point(tip), _integer_point(left), _integer_point(right)],
        fill=config.heading_arrow_rgb,
    )


def render_target_frames(
    input_frames: Sequence[np.ndarray],
    trajectory: MapTrajectory,
    viewport: MapViewport,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    if len(input_frames) != config.frames_per_sample:
        raise ValueError("Task 305 rendering requires exactly 60 Input frames")
    if len(trajectory.positions) != len(input_frames):
        raise ValueError("camera trajectory is not frame-aligned")
    height, width = input_frames[0].shape[:2]
    rectangle = panel_rectangle(width, height, config=config)
    x, y, panel_width, panel_height = rectangle
    panel_points = viewport.map_to_panel_pixels(trajectory.positions)
    target_frames: list[np.ndarray] = []
    for frame_index, source in enumerate(input_frames):
        if source.shape != input_frames[0].shape:
            raise ValueError("Input frame geometry changed during rendering")
        image = Image.fromarray(source.copy(), mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            [x, y, x + panel_width - 1, y + panel_height - 1],
            fill=config.panel_background_rgb,
            outline=config.panel_border_rgb,
            width=config.panel_border_width,
        )
        growing_points = panel_points[: frame_index + 1].copy()
        growing_points[:, 0] += x
        growing_points[:, 1] += y
        if len(growing_points) >= 2:
            draw.line(
                [_integer_point(point) for point in growing_points],
                fill=config.path_rgb,
                width=config.path_width,
                joint="curve",
            )
        current = growing_points[-1]
        _draw_heading_arrow(
            draw,
            current,
            trajectory.headings[frame_index],
            config=config,
        )
        cx, cy = _integer_point(current)
        radius = config.current_dot_radius
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=config.current_dot_rgb,
        )
        target_frames.append(np.asarray(image, dtype=np.uint8).copy())
    audit_preencode_relationship(input_frames, target_frames, rectangle)
    return target_frames, rectangle


def audit_preencode_relationship(
    input_frames: Sequence[np.ndarray],
    target_frames: Sequence[np.ndarray],
    rectangle: tuple[int, int, int, int],
) -> None:
    if len(input_frames) != len(target_frames) or not input_frames:
        raise ValueError("Input/Target pre-encode frame counts disagree")
    x, y, width, height = rectangle
    changed_inside = 0
    for index, (source, target) in enumerate(
        zip(input_frames, target_frames, strict=True)
    ):
        if (
            source.shape != target.shape
            or source.dtype != np.uint8
            or target.dtype != np.uint8
        ):
            raise ValueError(
                "Input/Target pre-encode frame geometry or dtype disagrees"
            )
        outside_equal = (
            np.array_equal(source[:y], target[:y])
            and np.array_equal(source[y + height :], target[y + height :])
            and np.array_equal(source[y : y + height, :x], target[y : y + height, :x])
            and np.array_equal(
                source[y : y + height, x + width :],
                target[y : y + height, x + width :],
            )
        )
        if not outside_equal:
            raise ValueError(f"Target frame {index} changes RGB outside the mini-map")
        if not np.array_equal(
            source[y : y + height, x : x + width],
            target[y : y + height, x : x + width],
        ):
            changed_inside += 1
    if changed_inside != len(input_frames):
        raise ValueError("every Target frame must visibly contain the mini-map overlay")


def encode_rgb_frames(
    frames: Sequence[np.ndarray],
    destination: str | Path,
    *,
    fps: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite video: {output}")
    if not frames:
        raise ValueError("cannot encode an empty frame sequence")
    height, width = frames[0].shape[:2]
    if any(
        frame.shape != (height, width, 3) or frame.dtype != np.uint8 for frame in frames
    ):
        raise ValueError("all encoded frames must be same-size uint8 RGB")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _executable("ffmpeg"),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "+bitexact",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-map_metadata",
        "-1",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        (
            "scale=in_range=full:out_range=limited:in_color_matrix=bt709:"
            "out_color_matrix=bt709:flags=accurate_rnd+bitexact,format=yuv420p"
        ),
        "-c:v",
        config.video_codec,
        "-preset",
        "medium",
        "-crf",
        str(config.video_crf),
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.video_threads),
        "-x264-params",
        (
            f"threads={config.video_threads}:keyint={len(frames)}:"
            f"min-keyint={len(frames)}:scenecut=0"
        ),
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "10000",
        "-n",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes(order="C"))
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        if output.exists():
            output.unlink()
        message = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg encode failed: {message}")


def _parse_rate(value: str) -> float:
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"invalid video frame rate: {value}") from error


def probe_video(path: str | Path) -> VideoProbe:
    command = [
        _executable("ffprobe"),
        "-v",
        "error",
        "-count_frames",
        "-show_streams",
        "-of",
        "json",
        str(Path(path)),
    ]
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    value = json.loads(result.stdout)
    streams = value.get("streams", [])
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    data = [stream for stream in streams if stream.get("codec_type") == "data"]
    if len(video) != 1:
        raise ValueError("video must contain exactly one video stream")
    stream = video[0]
    frame_text = stream.get("nb_read_frames")
    if not isinstance(frame_text, str) or not frame_text.isdigit():
        raise ValueError("ffprobe did not return an exact decoded frame count")
    fps = _parse_rate(stream.get("avg_frame_rate", "0/1"))
    return VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        num_frames=int(frame_text),
        codec_name=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        color_range=str(stream.get("color_range", "")),
        color_space=str(stream.get("color_space", "")),
        video_streams=len(video),
        audio_streams=len(audio),
        data_streams=len(data),
    )


def validate_probe(
    probe: VideoProbe,
    *,
    width: int,
    height: int,
    frame_count: int,
    fps: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if (
        probe.width,
        probe.height,
        probe.num_frames,
        round(probe.fps, 6),
    ) != (width, height, frame_count, float(fps)):
        raise ValueError(
            "encoded video timing or geometry disagrees with the task contract"
        )
    if (
        probe.codec_name != "h264"
        or probe.pixel_format != config.video_pixel_format
        or probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.data_streams != 0
    ):
        raise ValueError("encoded video stream/codec contract failed")
    if probe.color_range not in {"tv", "limited"}:
        raise ValueError("encoded video is not limited-range")
    if probe.color_space != "bt709":
        raise ValueError("encoded video does not declare BT.709")


def decode_rgb_frames(path: str | Path, probe: VideoProbe) -> np.ndarray:
    command = [
        _executable("ffmpeg"),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(Path(path)),
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    expected = probe.num_frames * probe.width * probe.height * 3
    if len(result.stdout) != expected:
        raise ValueError("decoded RGB byte count disagrees with video probe")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        probe.num_frames,
        probe.height,
        probe.width,
        3,
    )


def audit_encoded_background_identity(
    input_path: str | Path,
    target_path: str | Path,
    rectangle: tuple[int, int, int, int],
    *,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if input_probe != target_probe:
        raise ValueError("Input and Target encoded media properties differ")
    source = decode_rgb_frames(input_path, input_probe)
    target = decode_rgb_frames(target_path, target_probe)
    x, y, width, height = rectangle
    guard = config.decoded_chroma_guard
    guarded_x = max(0, x - guard)
    guarded_y = max(0, y - guard)
    guarded_right = min(input_probe.width, x + width + guard)
    guarded_bottom = min(input_probe.height, y + height + guard)
    outside_equal = (
        np.array_equal(source[:, :guarded_y], target[:, :guarded_y])
        and np.array_equal(source[:, guarded_bottom:], target[:, guarded_bottom:])
        and np.array_equal(
            source[:, guarded_y:guarded_bottom, :guarded_x],
            target[:, guarded_y:guarded_bottom, :guarded_x],
        )
        and np.array_equal(
            source[:, guarded_y:guarded_bottom, guarded_right:],
            target[:, guarded_y:guarded_bottom, guarded_right:],
        )
    )
    if not outside_equal:
        raise ValueError(
            "decoded Target changes pixels outside the frozen mini-map chroma guard"
        )
    for index in range(input_probe.num_frames):
        if np.array_equal(
            source[index, y : y + height, x : x + width],
            target[index, y : y + height, x : x + width],
        ):
            raise ValueError(f"decoded Target frame {index} has no visible mini-map")
