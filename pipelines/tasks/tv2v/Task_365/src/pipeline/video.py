"""Deterministic media encoding, action-card rendering, and pair audit."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_CONFIG, PipelineConfig

PSNR_AVERAGE = re.compile(r"average:([0-9.]+|inf)")


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    video_streams: int
    audio_streams: int
    data_streams: int

    def media_dict(self, file_name: str) -> dict[str, int | float | str]:
        return {
            "file": file_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: str | Path) -> VideoProbe:
    source = Path(path)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed for {source}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        if len(videos) != 1:
            raise ValueError("media must contain exactly one video stream")
        video = videos[0]
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        duration = float(video.get("duration") or payload["format"]["duration"])
        frame_text = video.get("nb_read_frames") or video.get("nb_frames")
        frames = int(frame_text) if frame_text not in (None, "N/A") else round(duration * fps)
        width, height = int(video["width"]), int(video["height"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"ffprobe returned incomplete data for {source}") from exc
    if not all(
        math.isfinite(float(value)) and float(value) > 0
        for value in (width, height, fps, frames, duration)
    ):
        raise ValueError(f"invalid media properties for {source}")
    return VideoProbe(
        width=width,
        height=height,
        fps=fps,
        num_frames=frames,
        duration_seconds=duration,
        codec_name=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        video_streams=1,
        audio_streams=sum(stream.get("codec_type") == "audio" for stream in streams),
        data_streams=sum(stream.get("codec_type") == "data" for stream in streams),
    )


def _run_ffmpeg(command: list[str], destination: Path) -> VideoProbe:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if (
        result.returncode != 0
        or not destination.is_file()
        or destination.stat().st_size <= 0
    ):
        raise ValueError(
            f"ffmpeg failed: {result.stderr.strip() or 'empty destination'}"
        )
    return probe_video(destination)


def _encoder_args(config: PipelineConfig, *, crf: int) -> list[str]:
    return [
        "-c:v",
        config.video_codec,
        "-preset",
        config.encoder_preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.video_threads),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
    ]


def encode_input(
    source: str | Path,
    destination: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe]:
    config.validate()
    source_path = Path(source)
    output_path = Path(destination)
    source_probe = probe_video(source_path)
    if abs(source_probe.fps - config.output_fps) > 0.01:
        raise ValueError(
            f"source FPS {source_probe.fps} differs from frozen {config.output_fps}"
        )
    expected_width = source_probe.width + source_probe.width % 2
    expected_height = source_probe.height + source_probe.height % 2
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        (
            f"setpts=N/({config.output_fps}*TB),"
            "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=black,format=yuv420p"
        ),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(source_probe.num_frames),
        *_encoder_args(config, crf=config.input_crf),
        str(output_path),
    ]
    probe = _run_ffmpeg(command, output_path)
    if (
        probe.codec_name != "h264"
        or probe.pixel_format != config.video_pixel_format
        or probe.audio_streams != 0
        or probe.data_streams != 0
        or (probe.width, probe.height) != (expected_width, expected_height)
        or abs(probe.fps - config.output_fps) > 0.01
        or probe.num_frames != source_probe.num_frames
    ):
        raise ValueError(f"Input violates the frozen media contract: {probe}")
    return source_probe, probe


def _text_width(font: ImageFont.ImageFont, text: str) -> int:
    left, _, right, _ = font.getbbox(text)
    return right - left


def _wrap(text: str, font: ImageFont.ImageFont, maximum_width: int) -> list[str]:
    words = text.split()
    if not words:
        raise ValueError("action label is empty")
    lines: list[str] = []
    current = ""
    for word in words:
        proposal = word if not current else f"{current} {word}"
        if _text_width(font, proposal) <= maximum_width:
            current = proposal
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_action_card(
    label: str,
    *,
    width: int,
    height: int,
    destination: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    normalized = " ".join(label.split())
    if not normalized or any(ord(character) < 32 for character in normalized):
        raise ValueError("action label must be printable and non-empty")
    label_size = max(15, min(42, round(height * 0.07)))
    header_size = max(11, round(label_size * 0.70))
    margin_x = max(10, round(width * 0.025))
    margin_y = max(9, round(height * 0.038))
    padding_x = max(8, round(width * 0.02))
    padding_y = max(7, round(height * 0.025))
    gap = max(3, round(height * 0.012))
    line_gap = max(2, round(height * 0.009))
    maximum_text_width = min(width - 2 * (margin_x + padding_x), max(150, round(width * 0.72)))
    regular = ImageFont.load_default(size=label_size)
    bold = ImageFont.load_default(size=header_size)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    lines = _wrap(normalized[:1].upper() + normalized[1:], regular, maximum_text_width)
    if len(lines) > 4:
        raise ValueError("action label exceeds the four-line card limit")
    header_bbox = draw.textbbox((0, 0), config.card_title, font=bold)
    header_height = header_bbox[3] - header_bbox[1]
    header_width = header_bbox[2] - header_bbox[0]
    line_boxes = [draw.textbbox((0, 0), line, font=regular) for line in lines]
    line_heights = [box[3] - box[1] for box in line_boxes]
    text_width = max(box[2] - box[0] for box in line_boxes)
    body_height = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    box_width = min(width - 2 * margin_x, max(header_width, text_width) + 2 * padding_x)
    box_height = padding_y + header_height + gap + body_height + padding_y
    x0, y0 = margin_x, margin_y
    x1, y1 = x0 + box_width, y0 + box_height
    if x1 > width or y1 > height:
        raise ValueError("action card does not fit the source geometry")
    radius = max(6, round(height * 0.03))
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=config.card_background_rgba)
    accent_width = max(3, round(width * 0.009))
    draw.rounded_rectangle(
        (x0, y0, x0 + accent_width, y1),
        radius=max(2, accent_width // 2),
        fill=config.card_accent_rgba,
    )
    text_x = x0 + padding_x
    cursor_y = y0 + padding_y
    draw.text((text_x, cursor_y), config.card_title, font=bold, fill=config.card_accent_rgba)
    cursor_y += header_height + gap
    for line, line_height in zip(lines, line_heights, strict=True):
        draw.text((text_x, cursor_y), line, font=regular, fill=config.card_text_rgba)
        cursor_y += line_height + line_gap
    output = Path(destination)
    canvas.save(output)
    return {
        "title": config.card_title,
        "action_text": normalized,
        "action_lines": lines,
        "card_bbox": [x0, y0, x1, y1],
        "encoded_support_bbox": [
            max(0, x0 - 4),
            max(0, y0 - 4),
            min(width, x1 + 4),
            min(height, y1 + 4),
        ],
        "canvas_size": [width, height],
        "font_source": "Pillow embedded default",
        "label_font_size": label_size,
        "header_font_size": header_size,
        "visible_frame_range": [0, "last"],
    }


def encode_target(
    input_video: str | Path,
    overlay_png: str | Path,
    destination: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    config.validate()
    input_path = Path(input_video)
    output_path = Path(destination)
    input_probe = probe_video(input_path)
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-loop",
        "1",
        "-i",
        str(overlay_png),
        "-filter_complex",
        "[0:v:0][1:v:0]overlay=0:0:format=yuv420:shortest=1,format=yuv420p[v]",
        "-map",
        "[v]",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(input_probe.num_frames),
        *_encoder_args(config, crf=config.target_crf),
        str(output_path),
    ]
    target_probe = _run_ffmpeg(command, output_path)
    if (
        target_probe.codec_name != "h264"
        or target_probe.pixel_format != config.video_pixel_format
        or target_probe.audio_streams != 0
        or target_probe.data_streams != 0
        or (target_probe.width, target_probe.height) != (input_probe.width, input_probe.height)
        or abs(target_probe.fps - input_probe.fps) > 0.01
        or target_probe.num_frames != input_probe.num_frames
        or abs(target_probe.duration_seconds - input_probe.duration_seconds) > 1.0 / config.output_fps
    ):
        raise ValueError("Target does not preserve the complete Input timeline")
    return target_probe


def _region_psnr(input_path: Path, target_path: Path, region: tuple[int, int, int, int]) -> float:
    x, y, width, height = region
    if width <= 0 or height <= 0:
        return math.inf
    graph = (
        f"[0:v]crop={width}:{height}:{x}:{y}[a];"
        f"[1:v]crop={width}:{height}:{x}:{y}[b];[a][b]psnr"
    )
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-i",
            str(input_path),
            "-i",
            str(target_path),
            "-filter_complex",
            graph,
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    match = PSNR_AVERAGE.search(result.stderr)
    if result.returncode != 0 or match is None:
        raise ValueError(f"cannot compute outside-card PSNR: {result.stderr[-500:]}")
    return math.inf if match.group(1) == "inf" else float(match.group(1))


def audit_pair(
    input_video: str | Path,
    target_video: str | Path,
    card_bbox: list[int],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    input_path, target_path = Path(input_video), Path(target_video)
    left = probe_video(input_path)
    right = probe_video(target_path)
    if (
        (left.width, left.height, left.num_frames) != (right.width, right.height, right.num_frames)
        or abs(left.fps - right.fps) > 0.01
        or abs(left.duration_seconds - right.duration_seconds) > 1.0 / config.output_fps
    ):
        raise ValueError("Input/Target media properties differ")
    x0, y0, x1, y1 = map(int, card_bbox)
    if not (0 <= x0 < x1 <= left.width and 0 <= y0 < y1 <= left.height):
        raise ValueError("card bbox is outside the frame")
    regions = [
        (0, 0, left.width, y0),
        (0, y1, left.width, left.height - y1),
        (0, y0, x0, y1 - y0),
        (x1, y0, left.width - x1, y1 - y0),
    ]
    psnr = [_region_psnr(input_path, target_path, region) for region in regions]
    finite = [value for value in psnr if math.isfinite(value)]
    minimum = min(finite) if finite else math.inf
    if minimum < 30.0:
        raise ValueError(
            f"outside-card decoded PSNR is too low: {minimum:.3f} dB; regions={psnr}"
        )
    reported_psnr = [
        "inf" if not math.isfinite(value) else value for value in psnr
    ]
    return {
        "input": left.media_dict("input_video.mp4"),
        "target": right.media_dict("target_video.mp4"),
        "outside_card_region_psnr_db": reported_psnr,
        "outside_card_minimum_psnr_db": (
            "inf" if not math.isfinite(minimum) else minimum
        ),
        "outside_card_all_regions_identical": not finite,
        "valid": True,
    }
