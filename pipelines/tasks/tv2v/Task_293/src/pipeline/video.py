"""Independent video probing and fixed-order three-view mosaic encoding."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .config import DEFAULT_CONFIG, PipelineConfig
from .manifests import EpisodeSpec


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    color_range: str
    video_streams: int
    audio_streams: int
    data_streams: int
    frame_timestamps_seconds: tuple[float, ...]

    def media_dict(self, file_name: str) -> dict[str, int | float | str]:
        return {
            "file": file_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _run_json(command: list[str], *, label: str) -> dict[str, object]:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(f"{label} failed: {result.stderr.strip()}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} did not return an object")
    return value


def probe_video(path: str | Path, *, ffprobe: str = "ffprobe") -> VideoProbe:
    source = Path(path)
    if not source.is_file() or source.is_symlink() or source.stat().st_size <= 0:
        raise ValueError(f"video must be a non-empty regular file: {source}")
    description = _run_json(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ],
        label=f"ffprobe stream audit for {source}",
    )
    frame_payload = _run_json(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(source),
        ],
        label=f"ffprobe frame audit for {source}",
    )
    try:
        streams = description["streams"]
        if not isinstance(streams, list):
            raise TypeError
        videos = [item for item in streams if item.get("codec_type") == "video"]
        if len(videos) != 1:
            raise ValueError("video file must contain exactly one video stream")
        video = videos[0]
        frames = frame_payload["frames"]
        if not isinstance(frames, list) or not frames:
            raise TypeError
        timestamps = tuple(float(item["best_effort_timestamp_time"]) for item in frames)
        width = int(video["width"])
        height = int(video["height"])
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        duration = float(description.get("format", {}).get("duration") or 0.0)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"ffprobe returned incomplete video facts for {source}"
        ) from error
    if (
        min(width, height, fps, duration, len(timestamps)) <= 0
        or not all(math.isfinite(item) for item in timestamps)
        or any(right <= left for left, right in zip(timestamps, timestamps[1:]))
    ):
        raise ValueError(f"video has invalid media/timestamp properties: {source}")
    return VideoProbe(
        width=width,
        height=height,
        fps=round(fps, 9),
        num_frames=len(timestamps),
        duration_seconds=duration,
        codec_name=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        color_range=str(video.get("color_range") or ""),
        video_streams=1,
        audio_streams=sum(item.get("codec_type") == "audio" for item in streams),
        data_streams=sum(item.get("codec_type") == "data" for item in streams),
        frame_timestamps_seconds=timestamps,
    )


def _validate_30hz_timestamps(
    timestamps: tuple[float, ...],
    *,
    tolerance_seconds: float,
    label: str,
    config: PipelineConfig,
) -> None:
    origin = timestamps[0]
    maximum_error = max(
        abs((observed - origin) - index / config.rate_hz)
        for index, observed in enumerate(timestamps)
    )
    if maximum_error > tolerance_seconds:
        raise ValueError(f"{label} frame PTS are not a continuous 30 Hz sequence")


def audit_synchronized_cameras(
    paths: tuple[Path, Path, Path],
    episode: EpisodeSpec,
    *,
    ffprobe: str = "ffprobe",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe, VideoProbe]:
    if len(paths) != len(config.ordered_views):
        raise ValueError("camera path order must be head,left_wrist,right_wrist")
    probes = tuple(probe_video(path, ffprobe=ffprobe) for path in paths)
    tolerance_seconds = config.timestamp_tolerance_ns / 1_000_000_000.0
    for (view, expected), observed in zip(episode.cameras, probes):
        if (
            observed.video_streams != 1
            or observed.audio_streams != 0
            or observed.data_streams != 0
            or observed.width != expected.width
            or observed.height != expected.height
            or observed.num_frames != expected.frame_count
            or abs(observed.fps - expected.fps) > 1e-6
        ):
            raise ValueError(f"{view} video differs from the frozen source manifest")
        _validate_30hz_timestamps(
            observed.frame_timestamps_seconds,
            tolerance_seconds=tolerance_seconds,
            label=view,
            config=config,
        )
    reference = probes[0].frame_timestamps_seconds
    for (view, _), probe in zip(episode.cameras[1:], probes[1:]):
        maximum_delta = max(
            abs(right - left)
            for left, right in zip(reference, probe.frame_timestamps_seconds)
        )
        if maximum_delta > tolerance_seconds:
            raise ValueError(f"{view} video PTS are not synchronized with head")
    return probes  # type: ignore[return-value]


def validate_output_probe(
    probe: VideoProbe,
    *,
    expected_frames: int,
    tile_width: int,
    tile_height: int,
    role: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if (
        probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.data_streams != 0
        or probe.codec_name != config.video_codec_name
        or probe.pixel_format != config.video_pixel_format
        or probe.color_range != config.video_color_range
        or (probe.width, probe.height) != (tile_width * 3, tile_height)
        or abs(probe.fps - config.rate_hz) > 1e-6
        or probe.num_frames != expected_frames
        or abs(probe.duration_seconds - expected_frames / config.rate_hz) > 0.01
    ):
        raise ValueError(f"{role} output violates the frozen media contract")
    _validate_30hz_timestamps(
        probe.frame_timestamps_seconds,
        tolerance_seconds=config.timestamp_tolerance_ns / 1_000_000_000.0,
        label=f"{role} output",
        config=config,
    )


def render_mosaic_window(
    sources: tuple[Path, Path, Path],
    destination: str | Path,
    *,
    start_frame: int,
    frame_count: int,
    tile_width: int,
    tile_height: int,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    if len(sources) != 3:
        raise ValueError(
            "renderer requires explicit head,left_wrist,right_wrist sources"
        )
    if start_frame < 0 or frame_count <= 0:
        raise ValueError("render window bounds are invalid")
    output = Path(destination)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite rendered video: {output}")
    stop_frame = start_frame + frame_count
    filters = []
    labels = ("head", "left", "right")
    for index, label in enumerate(labels):
        filters.append(
            f"[{index}:v:0]trim=start_frame={start_frame}:end_frame={stop_frame},"
            f"setpts=N/({config.rate_hz}*TB),scale={tile_width}:{tile_height}:"
            "flags=lanczos,"
            f"setsar=1[{label}]"
        )
    filters.append(
        "[head][left][right]hstack=inputs=3,format=" f"{config.video_pixel_format}[out]"
    )
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    for source in sources:
        command.extend(["-i", str(source)])
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-frames:v",
            str(frame_count),
            "-r",
            str(config.rate_hz),
            "-c:v",
            config.video_codec,
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            config.video_pixel_format,
            "-color_range",
            config.video_color_range,
            "-threads",
            str(config.video_threads),
            "-x264-params",
            "threads=1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if (
        result.returncode != 0
        or not output.is_file()
        or output.is_symlink()
        or output.stat().st_size <= 0
    ):
        raise ValueError(
            f"ffmpeg failed to render {output}: {result.stderr.strip() or 'no output'}"
        )
    probe = probe_video(output, ffprobe=ffprobe)
    validate_output_probe(
        probe,
        expected_frames=frame_count,
        tile_width=tile_width,
        tile_height=tile_height,
        role=output.stem,
        config=config,
    )
    return probe
