"""Deterministic frame-boundary splitting and independent media inspection."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

from .config import VIDEO_CODEC, VIDEO_CRF, VIDEO_PIXEL_FORMAT, VIDEO_PRESET


STREAM_VIDEO = re.compile(r"Stream #[^\n]+Video:")
STREAM_AUDIO = re.compile(r"Stream #[^\n]+Audio:")
VIDEO_CODEC_PATTERN = re.compile(r"Video:\s*([^, ]+)")
VIDEO_FORMAT_AND_SIZE = re.compile(
    r"Video:[^\n]+?,\s*([A-Za-z0-9_]+)(?:\([^)]*\))?,\s*([0-9]+)x([0-9]+)"
)
VIDEO_FPS = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+fps(?:,|\s)")
VIDEO_TBR = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+tbr(?:,|\s)")
VIDEO_TBN = re.compile(r"([0-9]+(?:\.[0-9]+)?)(k?)\s+tbn(?:,|\s|$)")
PSNR_AVERAGE = re.compile(r"PSNR[^\n]*average:([0-9]+(?:\.[0-9]+)?|inf)")
MINIMUM_SOURCE_WINDOW_PSNR_DB = 35.0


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
    rate_numerator: int = 0
    rate_denominator: int = 0


def _exact_rate(tbr: float, tbn_match: re.Match[str]) -> Fraction:
    time_base_hz = Decimal(tbn_match.group(1))
    if tbn_match.group(2) == "k":
        time_base_hz *= 1000
    if time_base_hz <= 0 or time_base_hz != time_base_hz.to_integral_value():
        raise ValueError("video stream time base is not a positive integer")
    time_base_hz_int = int(time_base_hz)
    duration_ticks = int(
        (time_base_hz / Decimal(str(tbr))).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )
    if duration_ticks <= 0:
        raise ValueError("video stream frame duration is invalid")
    rate = Fraction(time_base_hz_int, duration_ticks)
    if abs(float(rate) - tbr) > 0.01:
        raise ValueError("video stream rate cannot be recovered from tbr/tbn")
    return rate


def resolve_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError(f"ffmpeg executable does not exist: {path}")
        return str(path)
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def probe_media(
    path: Path,
    *,
    ffmpeg: str,
    expected_fps: float | None = None,
) -> MediaProbe:
    from imageio_ffmpeg import count_frames_and_secs

    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"media is missing or empty: {path}")
    num_frames, duration = count_frames_and_secs(str(path))
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = completed.stderr
    video_streams = len(STREAM_VIDEO.findall(streams))
    if video_streams != 1:
        raise ValueError(f"expected exactly one video stream, found {video_streams}: {path}")
    video_line = next(
        line.strip()
        for line in streams.splitlines()
        if "Stream #" in line and "Video:" in line
    )
    codec_match = VIDEO_CODEC_PATTERN.search(video_line)
    format_match = VIDEO_FORMAT_AND_SIZE.search(video_line)
    fps_match = VIDEO_FPS.search(video_line)
    tbr_match = VIDEO_TBR.search(video_line)
    tbn_match = VIDEO_TBN.search(video_line)
    if (
        codec_match is None
        or format_match is None
        or fps_match is None
        or tbr_match is None
        or tbn_match is None
        or num_frames <= 0
        or duration <= 0
    ):
        raise ValueError(f"invalid media probe: {path}")
    width = int(format_match.group(2))
    height = int(format_match.group(3))
    fps = float(fps_match.group(1))
    tbr = float(tbr_match.group(1))
    exact_rate = _exact_rate(tbr, tbn_match)
    if expected_fps is not None:
        # An MP4 can report endpoint-biased average FPS (for example 30.19)
        # even though its nominal cadence remains 29.97 tbr.
        # Normalize only an output whose nominal rate matches the already
        # probed source to FFmpeg's displayed precision. Source probing keeps
        # the original average-FPS behavior used for boundary calculation.
        if round(abs(tbr - expected_fps), 6) <= 0.01:
            fps = expected_fps
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError(f"invalid media dimensions or FPS: {path}")
    return MediaProbe(
        width=width,
        height=height,
        fps=fps,
        num_frames=int(num_frames),
        duration_seconds=float(duration),
        codec=codec_match.group(1),
        pixel_format=format_match.group(1),
        has_audio=bool(STREAM_AUDIO.search(streams)),
        rate_numerator=exact_rate.numerator,
        rate_denominator=exact_rate.denominator,
    )


def render_window(
    source: Path,
    destination: Path,
    *,
    start_frame: int,
    end_frame: int,
    fps: float,
    rate_numerator: int,
    rate_denominator: int,
    ffmpeg: str,
) -> None:
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("invalid source frame window")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite media: {destination}")
    if fps <= 0 or rate_numerator <= 0 or rate_denominator <= 0:
        raise ValueError("source FPS and exact rate must be positive")
    if abs(rate_numerator / rate_denominator - fps) > 0.01:
        raise ValueError("exact source rate differs from the displayed FPS")
    frame_count = end_frame - start_frame
    timestamp_expression = f"N*{rate_denominator}/({rate_numerator}*TB)"
    rate_options = ["-r", f"{rate_numerator}/{rate_denominator}"]
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        (
            f"trim=start_frame={start_frame}:end_frame={end_frame},"
            f"setpts={timestamp_expression}"
        ),
        "-frames:v",
        str(frame_count),
        *rate_options,
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        VIDEO_CODEC,
        "-preset",
        VIDEO_PRESET,
        "-crf",
        str(VIDEO_CRF),
        "-pix_fmt",
        VIDEO_PIXEL_FORMAT,
        "-threads",
        "1",
        "-bf",
        "0",
        "-sc_threshold",
        "0",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        "-n",
        str(destination),
    ]
    completed = subprocess.run(command, check=False, capture_output=True)
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", "replace")
        raise RuntimeError(f"ffmpeg frame-window render failed: {error}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("ffmpeg did not create non-empty media")


def validate_output_probe(
    probe: MediaProbe,
    *,
    source_probe: MediaProbe,
    expected_frames: int,
) -> None:
    if (probe.width, probe.height) != (source_probe.width, source_probe.height):
        raise ValueError("output geometry differs from the source clip")
    if abs(probe.fps - source_probe.fps) > 0.01:
        raise ValueError("output FPS differs from the source clip")
    if (
        probe.rate_numerator * source_probe.rate_denominator
        != source_probe.rate_numerator * probe.rate_denominator
    ):
        raise ValueError("output exact frame rate differs from the source clip")
    if probe.num_frames != expected_frames:
        raise ValueError("output frame count differs from the exact source window")
    if probe.codec not in {"h264", "libx264"}:
        raise ValueError("output codec is not H.264")
    if probe.pixel_format != VIDEO_PIXEL_FORMAT:
        raise ValueError("output pixel format is not yuv420p")
    if probe.has_audio:
        raise ValueError("canonical Task_498 output must be silent")


def compare_source_window(
    source: Path,
    output: Path,
    *,
    start_frame: int,
    end_frame: int,
    fps: float,
    ffmpeg: str,
) -> float:
    if start_frame < 0 or end_frame <= start_frame or fps <= 0:
        raise ValueError("invalid source comparison window")
    frame_count = end_frame - start_frame
    reference = (
        f"[0:v:0]trim=start_frame={start_frame}:end_frame={end_frame},"
        f"setpts=N/({fps}*TB)[reference]"
    )
    candidate = f"[1:v:0]setpts=N/({fps}*TB)[candidate]"
    completed = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "info",
            "-nostdin",
            "-i",
            str(source),
            "-i",
            str(output),
            "-filter_complex",
            f"{reference};{candidate};[reference][candidate]psnr",
            "-frames:v",
            str(frame_count),
            "-an",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(f"source-window comparison failed: {completed.stderr}")
    match = PSNR_AVERAGE.search(completed.stderr)
    if match is None:
        raise ValueError("source-window comparison emitted no PSNR result")
    psnr = float("inf") if match.group(1) == "inf" else float(match.group(1))
    if psnr < MINIMUM_SOURCE_WINDOW_PSNR_DB:
        raise ValueError(
            f"output does not preserve the exact ordered source window: PSNR={psnr:.3f} dB"
        )
    return psnr
