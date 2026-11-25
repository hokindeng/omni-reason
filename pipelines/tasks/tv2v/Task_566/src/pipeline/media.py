"""Native-geometry caption rendering and decoded-frame relationship audits."""

from __future__ import annotations

import json
import math
import subprocess
import textwrap
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .config import FONT_FILE, normalize_caption


@dataclass(frozen=True)
class CaptionLayout:
    text: str
    font_size: int
    line_spacing: int
    band_height: int
    lines: tuple[str, ...]


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"media command failed ({result.returncode}): {detail}")
    return result


def _fraction(value: str) -> float:
    result = float(Fraction(value))
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"invalid media rate: {value}")
    return result


def video_metadata(path: Path) -> dict[str, int | float]:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    frames = int(stream["nb_frames"])
    fps = _fraction(stream["avg_frame_rate"])
    duration = float(payload["format"]["duration"])
    if min(width, height, frames, fps, duration) <= 0:
        raise ValueError(f"invalid video properties: {path}")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frames,
    }


def stream_types(path: Path) -> tuple[str, ...]:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(path),
        ]
    )
    payload = json.loads(result.stdout)
    types = tuple(
        str(stream.get("codec_type", "")) for stream in payload.get("streams", [])
    )
    if not types or any(not value for value in types):
        raise ValueError(f"invalid stream inventory: {path}")
    return types


def normalize_input(source: Path, output: Path) -> None:
    """Preserve the native video bitstream while removing non-video streams."""

    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    if video_metadata(source) != video_metadata(output):
        raise ValueError(
            "video-only Input normalization changed native video properties"
        )
    if stream_types(output) != ("video",):
        raise ValueError("normalized Input must contain exactly one video stream")


def caption_layout(caption: str, width: int, height: int) -> CaptionLayout:
    caption = normalize_caption(caption)
    if width <= 0 or height <= 0:
        raise ValueError("video geometry must be positive")
    maximum_band = max(1, int(round(height * 0.34)))
    maximum_band -= maximum_band % 2
    starting_size = max(16, int(round(height * 0.050)))
    minimum_size = max(13, int(round(height * 0.027)))
    for font_size in range(starting_size, minimum_size - 1, -1):
        approximate_character_width = font_size * 0.58
        line_width = max(10, int((width * 0.88) / approximate_character_width))
        lines = tuple(
            textwrap.wrap(
                caption,
                width=line_width,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
        if not lines:
            continue
        line_spacing = max(2, int(round(font_size * 0.22)))
        text_height = len(lines) * font_size + (len(lines) - 1) * line_spacing
        vertical_padding = max(12, int(round(height * 0.025)))
        band_height = max(
            int(round(height * 0.16)),
            text_height + vertical_padding * 2,
        )
        band_height += band_height % 2
        if band_height <= maximum_band:
            return CaptionLayout(
                text=caption,
                font_size=font_size,
                line_spacing=line_spacing,
                band_height=band_height,
                lines=lines,
            )
    raise ValueError("caption cannot fit the derived readable bottom safe area")


def render_target(
    input_video: Path, caption: str, output: Path, work: Path
) -> CaptionLayout:
    media = video_metadata(input_video)
    layout = caption_layout(caption, int(media["width"]), int(media["height"]))
    text_path = work / "caption.txt"
    text_path.write_text("\n".join(layout.lines) + "\n", encoding="utf-8")
    text_height = (
        len(layout.lines) * layout.font_size
        + (len(layout.lines) - 1) * layout.line_spacing
    )
    y = (
        int(media["height"])
        - layout.band_height
        + (layout.band_height - text_height) // 2
    )
    filter_graph = (
        f"drawbox=x=0:y=ih-{layout.band_height}:w=iw:h={layout.band_height}:"
        "color=black@0.66:t=fill,"
        f"drawtext=fontfile={FONT_FILE}:textfile={text_path}:"
        f"fontcolor=white:fontsize={layout.font_size}:"
        f"line_spacing={layout.line_spacing}:borderw=2:bordercolor=black:"
        f"x=(w-text_w)/2:y={y}"
    )
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-an",
            "-map_metadata",
            "-1",
            "-filter:v",
            filter_graph,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(media["num_frames"]),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            str(output),
        ]
    )
    return layout
    if stream_types(output) != ("video",):
        raise ValueError("Target must contain exactly one video stream")


def decode_video(path: Path) -> None:
    _run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"])


def _framemd5_region(path: Path, crop: str) -> list[str]:
    result = _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            crop,
            "-f",
            "framemd5",
            "-",
        ]
    )
    records = [
        line for line in result.stdout.splitlines() if line and not line.startswith("#")
    ]
    if not records:
        raise ValueError("decoded-frame audit produced no frame hashes")
    return records


def audit_pair(
    input_video: Path, target_video: Path, band_height: int
) -> dict[str, Any]:
    input_media = video_metadata(input_video)
    target_media = video_metadata(target_video)
    for field in ("width", "height", "num_frames"):
        if int(input_media[field]) != int(target_media[field]):
            raise ValueError(f"Input/Target {field} mismatch")
    if abs(float(input_media["fps"]) - float(target_media["fps"])) > 0.0001:
        raise ValueError("Input/Target FPS mismatch")
    if not 0 < band_height < int(input_media["height"]):
        raise ValueError("caption band is outside the video")
    decode_video(input_video)
    decode_video(target_video)
    outside_height = int(input_media["height"]) - band_height
    outside_crop = f"crop=iw:{outside_height}:0:0"
    inside_crop = f"crop=iw:{band_height}:0:ih-{band_height}"
    input_outside = _framemd5_region(input_video, outside_crop)
    target_outside = _framemd5_region(target_video, outside_crop)
    if input_outside != target_outside:
        raise ValueError("decoded pixels changed outside the caption band")
    input_inside = _framemd5_region(input_video, inside_crop)
    target_inside = _framemd5_region(target_video, inside_crop)
    if len(input_inside) != len(target_inside):
        raise ValueError("caption-band frame-count mismatch")
    changed = sum(
        source != target for source, target in zip(input_inside, target_inside)
    )
    if changed != len(input_inside):
        raise ValueError("caption band did not change on every decoded frame")
    return {
        "decoded_frame_count": len(input_inside),
        "outside_caption_band_frame_hashes_identical": True,
        "changed_caption_band_frames": changed,
        "caption_band_height": band_height,
    }
