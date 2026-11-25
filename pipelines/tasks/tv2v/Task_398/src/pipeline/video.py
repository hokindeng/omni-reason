"""Deterministic media normalization, score rendering, and pair audit."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec: str
    pixel_format: str

    def media_dict(self, filename: str) -> dict[str, Any]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _binary(environment: str, default: str) -> str:
    return os.environ.get(environment, default)


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command[0]}\n{result.stderr.strip()}"
        )
    return result


def probe_video(path: str | Path) -> VideoProbe:
    source = Path(path)
    payload = json.loads(
        _run(
            [
                _binary("FFPROBE_BIN", "ffprobe"),
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(source),
            ]
        ).stdout
    )
    streams = payload.get("streams") or []
    video_streams = [item for item in streams if item.get("codec_type") == "video"]
    if len(video_streams) != 1:
        raise ValueError(f"{source} must contain exactly one video stream")
    stream = video_streams[0]
    fps_fraction = Fraction(stream.get("r_frame_rate") or stream["avg_frame_rate"])
    fps = float(fps_fraction)
    frames_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frames_text or frames_text == "N/A":
        raise ValueError(f"ffprobe could not count all frames: {source}")
    # MP4 stream duration can be shorter than its final presentation timestamp when
    # the last frame follows a cadence gap.  The container duration remains the
    # authoritative complete-playback duration and is stable across the lossless
    # score overlay, so prefer it for Input/Target timeline comparison.
    duration_text = payload.get("format", {}).get("duration") or stream.get("duration")
    result = VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        num_frames=int(frames_text),
        duration_seconds=float(duration_text),
        codec=str(stream.get("codec_name") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
    )
    if min(result.width, result.height, result.fps, result.num_frames) <= 0:
        raise ValueError(f"invalid media probe: {source}")
    if not math.isfinite(result.duration_seconds) or result.duration_seconds <= 0:
        raise ValueError(f"invalid media duration: {source}")
    return result


def _encoding_tail(*, crf: int, config: PipelineConfig) -> list[str]:
    return [
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        "libx264",
        "-preset",
        config.preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(config.encoding_threads),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        *_passthrough_timing_args(),
    ]


def _passthrough_timing_args() -> list[str]:
    first_line = _run([_binary("FFMPEG_BIN", "ffmpeg"), "-version"]).stdout.splitlines()[0]
    match = re.search(r"ffmpeg version\s+(\d+)", first_line)
    if not match:
        raise ValueError("cannot determine FFmpeg major version")
    return ["-fps_mode", "passthrough"] if int(match.group(1)) >= 5 else ["-vsync", "0"]


def encode_input(
    source: str | Path,
    destination: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe]:
    source_probe = probe_video(source)
    _run(
        [
            _binary("FFMPEG_BIN", "ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            (
                "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,"
                "setpts=PTS-STARTPTS"
            ),
            *_encoding_tail(crf=config.crf_input, config=config),
            str(destination),
        ]
    )
    return source_probe, probe_video(destination)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=max(5, size))


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: int,
    max_height: int,
    preferred_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for size in range(max(5, preferred_size), 4, -1):
        font = _font(size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        if right - left <= max_width and bottom - top <= max_height:
            return font
    raise ValueError("source geometry is too small for legible score text")


def render_score_panel(
    *,
    displayed_mos: str,
    mos: float,
    width: int,
    height: int,
    destination: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    if not 0 <= mos <= 100:
        raise ValueError("MOS must lie on the 0–100 scale")
    margin = max(2, 2 * round(width * 0.0125 / 2))
    panel_width, panel_height = config.score_panel_dimensions(width, height)
    if not config.supports_legible_score_panel(width, height):
        raise ValueError("source geometry is too small for a legible score panel")
    x0, y0 = margin, margin
    x1, y1 = x0 + panel_width, y0 + panel_height
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    radius = max(2, round(panel_height * 0.09))
    draw.rounded_rectangle(
        (x0, y0, x1 - 1, y1 - 1),
        radius=radius,
        fill=(8, 14, 24, 224),
        outline=(255, 255, 255, 215),
        width=max(1, round(panel_height * 0.018)),
    )
    pad = max(2, round(panel_height * 0.08))
    text_width = panel_width - 2 * pad
    compact = panel_height < 56
    if compact:
        score_text = f"{displayed_mos}/100"
        score_font = _fit_font(
            draw,
            score_text,
            max_width=text_width,
            max_height=max(5, round(panel_height * 0.55)),
            preferred_size=round(panel_height * 0.43),
        )
        draw.text(
            (x0 + pad, y0 + 1),
            score_text,
            font=score_font,
            fill=(255, 255, 255, 255),
        )
    else:
        title_font = _fit_font(
            draw,
            "HUMAN QUALITY",
            max_width=text_width,
            max_height=round(panel_height * 0.25),
            preferred_size=round(panel_height * 0.16),
        )
        score_font = _fit_font(
            draw,
            f"{displayed_mos} / 100",
            max_width=text_width,
            max_height=round(panel_height * 0.32),
            preferred_size=round(panel_height * 0.23),
        )
        draw.text(
            (x0 + pad, y0 + pad),
            "HUMAN QUALITY",
            font=title_font,
            fill=(210, 224, 244, 255),
        )
        title_bbox = draw.textbbox((0, 0), "HUMAN QUALITY", font=title_font)
        title_height = title_bbox[3] - title_bbox[1]
        score_y = y0 + pad + title_height + max(1, round(panel_height * 0.025))
        draw.text(
            (x0 + pad, score_y),
            f"{displayed_mos} / 100",
            font=score_font,
            fill=(255, 255, 255, 255),
        )
    gauge_x0 = x0 + pad
    gauge_x1 = x1 - pad
    gauge_height = max(2, round(panel_height * 0.07))
    gauge_y0 = y1 - pad - gauge_height
    gauge_y1 = gauge_y0 + gauge_height
    draw.rounded_rectangle(
        (gauge_x0, gauge_y0, gauge_x1, gauge_y1),
        radius=max(1, gauge_height // 2),
        fill=(82, 96, 116, 255),
    )
    marker_x = round(gauge_x0 + (gauge_x1 - gauge_x0) * mos / 100.0)
    draw.rounded_rectangle(
        (gauge_x0, gauge_y0, marker_x, gauge_y1),
        radius=max(1, gauge_height // 2),
        fill=(52, 163, 255, 255),
    )
    marker_radius = max(2, round(panel_height * 0.045))
    draw.ellipse(
        (
            marker_x - marker_radius,
            (gauge_y0 + gauge_y1) // 2 - marker_radius,
            marker_x + marker_radius,
            (gauge_y0 + gauge_y1) // 2 + marker_radius,
        ),
        fill=(255, 255, 255, 255),
        outline=(8, 14, 24, 255),
        width=1,
    )
    image.save(destination, format="PNG", optimize=False, compress_level=9)
    return {
        "display_text": f"{displayed_mos} / 100",
        "score_scale": [0, 100],
        "position": "top-left",
        "layout": "compact" if compact else "standard",
        "panel_width_fraction": 0.30,
        "panel_aspect_ratio": 3.2,
        "panel_bbox_xyxy": [x0, y0, x1, y1],
        "gauge_bbox_xyxy": [gauge_x0, gauge_y0, gauge_x1, gauge_y1],
        "gauge_marker_x": marker_x,
    }


def encode_target(
    input_video: str | Path,
    panel: str | Path,
    destination: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    input_probe = probe_video(input_video)
    _run(
        [
            _binary("FFMPEG_BIN", "ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(input_video),
            "-i",
            str(panel),
            "-filter_complex",
            (
                "[0:v:0][1:v:0]overlay=0:0:eof_action=repeat:"
                "shortest=0:format=yuv420[v]"
            ),
            "-map",
            "[v]",
            *_encoding_tail(crf=config.crf_target, config=config),
            "-frames:v",
            str(input_probe.num_frames),
            str(destination),
        ]
    )
    return probe_video(destination)


def _parse_ssim_value(stderr: str) -> float:
    match = re.findall(r"All:([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))", stderr)
    if not match:
        raise ValueError("FFmpeg did not report SSIM")
    value = float(match[-1])
    if not -1 <= value <= 1:
        raise ValueError(f"FFmpeg reported invalid SSIM: {value}")
    return value


def _ssim(
    input_video: Path,
    target_video: Path,
    crop: tuple[int, int, int, int],
) -> float:
    x, y, width, height = crop
    expression = (
        f"[0:v]crop={width}:{height}:{x}:{y}[a];"
        f"[1:v]crop={width}:{height}:{x}:{y}[b];[a][b]ssim"
    )
    result = _run(
        [
            _binary("FFMPEG_BIN", "ffmpeg"),
            "-v",
            "info",
            "-nostdin",
            "-i",
            str(input_video),
            "-i",
            str(target_video),
            "-lavfi",
            expression,
            "-f",
            "null",
            "-",
        ]
    )
    return _parse_ssim_value(result.stderr)


def audit_pair(
    input_video: str | Path,
    target_video: str | Path,
    panel_bbox: list[int],
) -> dict[str, Any]:
    input_path, target_path = Path(input_video), Path(target_video)
    input_probe, target_probe = probe_video(input_path), probe_video(target_path)
    if (
        input_probe.width != target_probe.width
        or input_probe.height != target_probe.height
        or input_probe.num_frames != target_probe.num_frames
        or abs(input_probe.fps - target_probe.fps) > 1e-6
        or abs(input_probe.duration_seconds - target_probe.duration_seconds) > 0.05
    ):
        raise ValueError("Input and Target timeline/geometry differ")
    if input_probe.codec != "h264" or target_probe.codec != "h264":
        raise ValueError("Input and Target must use H.264")
    if input_probe.pixel_format != "yuv420p" or target_probe.pixel_format != "yuv420p":
        raise ValueError("Input and Target must use yuv420p")
    x0, y0, x1, y1 = panel_bbox
    # FFmpeg's SSIM filter reports nan chroma values for a crop shorter than
    # its 16-pixel comparison window. Expand only the audit crop (never the
    # rendered panel) so every accepted boundary panel remains measurable.
    inside_width = max(16, x1 - x0)
    inside_height = max(16, y1 - y0)
    inside_x = min(x0, input_probe.width - inside_width)
    inside_y = min(y0, input_probe.height - inside_height)
    inside_crop = (inside_x, inside_y, inside_width, inside_height)
    inside = _ssim(input_path, target_path, inside_crop)
    border = 6
    if input_probe.width - x1 - border >= 16:
        outside_crop = (x1 + border, 0, input_probe.width - x1 - border, input_probe.height)
    elif input_probe.height - y1 - border >= 16:
        outside_crop = (0, y1 + border, input_probe.width, input_probe.height - y1 - border)
    else:
        raise ValueError("no usable region remains outside the score panel")
    outside = _ssim(input_path, target_path, outside_crop)
    if inside >= 0.995:
        raise ValueError("score panel does not materially change Target pixels")
    if outside < 0.97:
        raise ValueError("Target changes too much outside the score panel")
    return {
        "inside_panel_ssim": inside,
        "inside_audit_crop_xywh": list(inside_crop),
        "outside_panel_ssim": outside,
        "outside_crop_xywh": list(outside_crop),
        "complete_decode": True,
        "timeline_match": True,
    }
