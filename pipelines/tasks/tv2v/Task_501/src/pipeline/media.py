"""Deterministic frame-window rendering and independent media checks."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

from .config import MINIMUM_SOURCE_WINDOW_PSNR_DB, VIDEO_CODEC, VIDEO_CRF, VIDEO_PIXEL_FORMAT, VIDEO_PRESET


STREAM_VIDEO = re.compile(r"Stream #[^\n]+Video:")
STREAM_AUDIO = re.compile(r"Stream #[^\n]+Audio:")
VIDEO_CODEC_PATTERN = re.compile(r"Video:\s*([^, ]+)")
VIDEO_FORMAT_AND_SIZE = re.compile(r"Video:[^\n]+?,\s*([A-Za-z0-9_]+)(?:\([^)]*\))?,\s*([0-9]+)x([0-9]+)")
VIDEO_FPS = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+fps(?:,|\s)")
VIDEO_TBR = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+tbr(?:,|\s)")
VIDEO_TBN = re.compile(r"([0-9]+(?:\.[0-9]+)?)(k?)\s+tbn(?:,|\s|$)")
PSNR_AVERAGE = re.compile(r"PSNR[^\n]*average:([0-9]+(?:\.[0-9]+)?|inf)")


@dataclass(frozen=True)
class MediaProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec: str
    pixel_format: str
    has_audio: bool
    rate_numerator: int
    rate_denominator: int


def resolve_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError(f"ffmpeg executable does not exist: {path}")
        return str(path)
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def _exact_rate(tbr: float, tbn_match: re.Match[str]) -> Fraction:
    time_base_hz = Decimal(tbn_match.group(1))
    if tbn_match.group(2) == "k":
        time_base_hz *= 1000
    if time_base_hz <= 0 or time_base_hz != time_base_hz.to_integral_value():
        raise ValueError("video stream time base is not a positive integer")
    duration_ticks = int((time_base_hz / Decimal(str(tbr))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if duration_ticks <= 0:
        raise ValueError("video stream frame duration is invalid")
    rate = Fraction(int(time_base_hz), duration_ticks)
    if abs(float(rate) - tbr) > 0.01:
        raise ValueError("video stream rate cannot be recovered from tbr/tbn")
    return rate


def probe_media(path: Path, *, ffmpeg: str, expected_rate: Fraction | None = None) -> MediaProbe:
    from imageio_ffmpeg import count_frames_and_secs
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"media is missing or empty: {path}")
    num_frames, duration = count_frames_and_secs(str(path))
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)], check=False,
        capture_output=True, text=True, encoding="utf-8",
    )
    streams = completed.stderr
    if len(STREAM_VIDEO.findall(streams)) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    line = next(item.strip() for item in streams.splitlines() if "Stream #" in item and "Video:" in item)
    codec_match = VIDEO_CODEC_PATTERN.search(line)
    format_match = VIDEO_FORMAT_AND_SIZE.search(line)
    fps_match = VIDEO_FPS.search(line)
    tbr_match = VIDEO_TBR.search(line)
    tbn_match = VIDEO_TBN.search(line)
    if any(match is None for match in (codec_match, format_match, fps_match, tbr_match, tbn_match)) or num_frames <= 0 or duration <= 0:
        raise ValueError(f"invalid media probe: {path}")
    rate = _exact_rate(float(tbr_match.group(1)), tbn_match)
    if expected_rate is not None and rate != expected_rate:
        raise ValueError("output exact frame rate differs from source")
    return MediaProbe(
        width=int(format_match.group(2)), height=int(format_match.group(3)),
        fps=float(rate), num_frames=int(num_frames), duration_seconds=float(duration),
        codec=codec_match.group(1), pixel_format=format_match.group(1),
        has_audio=bool(STREAM_AUDIO.search(streams)),
        rate_numerator=rate.numerator, rate_denominator=rate.denominator,
    )


def frame_at(seconds: float, *, rate_numerator: int, rate_denominator: int) -> int:
    if seconds < 0 or rate_numerator <= 0 or rate_denominator <= 0:
        raise ValueError("invalid timestamp or frame rate")
    value = Decimal(str(seconds)) * Decimal(rate_numerator) / Decimal(rate_denominator)
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def render_window(
    source: Path, destination: Path, *, start_frame: int, end_frame: int,
    rate_numerator: int, rate_denominator: int, ffmpeg: str,
) -> None:
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("invalid source frame window")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite media: {destination}")
    count = end_frame - start_frame
    timestamp = f"N*{rate_denominator}/({rate_numerator}*TB)"
    completed = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source),
            "-map", "0:v:0", "-vf", f"trim=start_frame={start_frame}:end_frame={end_frame},setpts={timestamp}",
            "-frames:v", str(count), "-r", f"{rate_numerator}/{rate_denominator}", "-an",
            "-map_metadata", "-1", "-c:v", VIDEO_CODEC, "-preset", VIDEO_PRESET,
            "-crf", str(VIDEO_CRF), "-pix_fmt", VIDEO_PIXEL_FORMAT, "-threads", "1",
            "-bf", "0", "-sc_threshold", "0", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-movflags", "+faststart", "-n", str(destination),
        ],
        check=False, capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {completed.stderr.decode('utf-8', 'replace')}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("ffmpeg did not create non-empty media")


def validate_output_probe(probe: MediaProbe, *, source: MediaProbe, expected_frames: int) -> None:
    if (probe.width, probe.height) != (source.width, source.height):
        raise ValueError("output geometry differs from source")
    if (probe.rate_numerator, probe.rate_denominator) != (source.rate_numerator, source.rate_denominator):
        raise ValueError("output frame rate differs from source")
    if probe.num_frames != expected_frames:
        raise ValueError("output frame count differs from exact source window")
    if probe.codec not in {"h264", "libx264"} or probe.pixel_format != VIDEO_PIXEL_FORMAT:
        raise ValueError("output encoding contract failed")
    if probe.has_audio:
        raise ValueError("canonical Task_501 output must be silent")


def compare_source_window(
    source: Path, output: Path, *, start_frame: int, end_frame: int,
    rate_numerator: int, rate_denominator: int, ffmpeg: str,
) -> float:
    count = end_frame - start_frame
    rate = f"{rate_numerator}/{rate_denominator}"
    reference = f"[0:v:0]trim=start_frame={start_frame}:end_frame={end_frame},setpts=N/({rate}*TB)[reference]"
    candidate = f"[1:v:0]setpts=N/({rate}*TB)[candidate]"
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "info", "-nostdin", "-i", str(source), "-i", str(output),
         "-filter_complex", f"{reference};{candidate};[reference][candidate]psnr",
         "-frames:v", str(count), "-an", "-f", "null", "-"],
        check=False, capture_output=True, text=True, encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(f"source-window comparison failed: {completed.stderr}")
    match = PSNR_AVERAGE.search(completed.stderr)
    if match is None:
        raise ValueError("source-window comparison emitted no PSNR")
    psnr = float("inf") if match.group(1) == "inf" else float(match.group(1))
    if psnr < MINIMUM_SOURCE_WINDOW_PSNR_DB:
        raise ValueError(f"rendered output does not preserve the source window: PSNR={psnr:.3f} dB")
    return psnr
