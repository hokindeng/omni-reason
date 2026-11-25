"""Exact source download, decoded-frame probing, extraction, and encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .cache import (
    SOURCE_CACHE_DISABLED,
    SOURCE_CACHE_REQUIRED,
    load_source_cache_entry,
)
from .config import CRF, FPS, OUTPUT_WIDTH
from .mapping import CandidateRejected, signed_round_half_away_from_zero
from .source import SourceCandidate


@dataclass(frozen=True)
class DecodedVideo:
    path: Path
    pts_us: tuple[int, ...]


@dataclass(frozen=True)
class RetrievedVideo:
    path: Path
    resolved_video_id: str
    format_id: str


def _run(command: list[str], reason_code: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CandidateRejected(reason_code) from exc


def retrieve_video(candidate: SourceCandidate, work_directory: Path) -> RetrievedVideo:
    """Retrieve the complete selected video stream and verify the resolved source ID."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is required for source retrieval") from exc
    output_template = str(work_directory / "source.%(ext)s")
    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "bv*[height<=720][ext=mp4]/bv*[height<=720]/bv",
        "outtmpl": output_template,
        "overwrites": True,
        "writethumbnail": False,
        "writeinfojson": False,
        "writesubtitles": False,
        "socket_timeout": 30,
        "retries": 2,
        "sleep_interval": 1,
        "max_sleep_interval": 3,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(candidate.youtube_url, download=True)
            resolved_id = str(info.get("id", ""))
            format_id = str(info.get("format_id") or "unknown")
            filename = Path(downloader.prepare_filename(info))
    except Exception as exc:
        raise CandidateRejected("source_unavailable") from exc
    if resolved_id != candidate.video_id:
        raise CandidateRejected("source_id_mismatch")
    if not filename.is_file():
        matches = list(work_directory.glob("source.*"))
        if len(matches) != 1:
            raise CandidateRejected("source_unavailable")
        filename = matches[0]
    return RetrievedVideo(
        path=filename,
        resolved_video_id=resolved_id,
        format_id=format_id,
    )


def download_video(
    candidate: SourceCandidate,
    work_directory: Path,
    *,
    source_cache_root: Path | None = None,
    source_cache_policy: str = SOURCE_CACHE_DISABLED,
) -> Path:
    """Return an exact full source from verified cache or existing direct retrieval."""
    if source_cache_policy == SOURCE_CACHE_REQUIRED:
        if source_cache_root is None:
            raise ValueError("required source cache policy needs a cache root")
        return load_source_cache_entry(source_cache_root, candidate).path
    if source_cache_policy != SOURCE_CACHE_DISABLED:
        raise ValueError(f"unsupported source cache policy: {source_cache_policy}")
    if source_cache_root is not None:
        raise ValueError("source cache root must not be supplied in disabled mode")
    return retrieve_video(candidate, work_directory).path


def probe_decoded_video(path: Path) -> DecodedVideo:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=time_base:frame=best_effort_timestamp",
            "-of",
            "json",
            str(path),
        ],
        "decode_failed",
    )
    try:
        payload = json.loads(result.stdout)
        numerator_text, denominator_text = payload["streams"][0]["time_base"].split("/")
        time_base = Fraction(int(numerator_text), int(denominator_text))
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CandidateRejected("decode_failed") from exc
    pts_us: list[int] = []
    for frame in payload.get("frames", []):
        value = frame.get("best_effort_timestamp")
        if value in (None, "N/A"):
            raise CandidateRejected("missing_frame_pts")
        try:
            timestamp = int(value)
        except (TypeError, ValueError) as exc:
            raise CandidateRejected("missing_frame_pts") from exc
        pts_us.append(
            signed_round_half_away_from_zero(
                timestamp * time_base.numerator * 1_000_000, time_base.denominator
            )
        )
    if not pts_us:
        raise CandidateRejected("decode_failed")
    if any(right <= left for left, right in zip(pts_us, pts_us[1:])):
        raise CandidateRejected("non_increasing_frame_pts")
    return DecodedVideo(path=path, pts_us=tuple(pts_us))


def extract_interval_frames(
    decoded: DecodedVideo,
    first_index: int,
    last_index: int,
    destination: Path,
) -> list[Path]:
    if first_index < 0 or last_index < first_index or last_index >= len(decoded.pts_us):
        raise ValueError("invalid decoded-frame interval")
    destination.mkdir(parents=True, exist_ok=False)
    selector = (
        f"select=between(n\\,{first_index}\\,{last_index}),scale={OUTPUT_WIDTH}:-2"
    )
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(decoded.path),
            "-vf",
            selector,
            "-fps_mode",
            "passthrough",
            str(destination / "%06d.png"),
        ],
        "decode_failed",
    )
    frames = sorted(destination.glob("*.png"))
    expected = last_index - first_index + 1
    if len(frames) != expected:
        raise CandidateRejected("decode_failed")
    return frames


def _encode_sequence(sequence_directory: Path, output_path: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(sequence_directory / "%06d.png"),
            "-c:v",
            "libx264",
            "-crf",
            str(CRF),
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        "decode_failed",
    )


def render_pair(
    interval_frames: list[Path],
    interval_first_index: int,
    target_decoded_indices: tuple[int, ...],
    sparse_target_indices: tuple[int, ...],
    destination: Path,
) -> tuple[Path, Path]:
    target_sequence = destination / "target-sequence"
    input_sequence = destination / "input-sequence"
    target_sequence.mkdir()
    input_sequence.mkdir()
    selected_frames: list[Path] = []
    for output_index, decoded_index in enumerate(target_decoded_indices, start=1):
        source = interval_frames[decoded_index - interval_first_index]
        selected_frames.append(source)
        shutil.copyfile(source, target_sequence / f"{output_index:06d}.png")
    input_index = 1
    for target_index in sparse_target_indices:
        source = selected_frames[target_index]
        for _ in range(10):
            shutil.copyfile(source, input_sequence / f"{input_index:06d}.png")
            input_index += 1
    input_path = destination / "input_video.mp4"
    target_path = destination / "target_video.mp4"
    _encode_sequence(input_sequence, input_path)
    _encode_sequence(target_sequence, target_path)
    return input_path, target_path
