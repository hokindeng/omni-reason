"""Deterministic browser-safe MP4 handling and complete decode checks."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    fps_fraction: str
    num_frames: int
    codec: str
    pixel_format: str


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")


def probe(path: Path) -> MediaInfo:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one primary video stream in {path}")
    stream = streams[0]
    # Use the stream's nominal frame rate. A copy-only MP4 remux can perturb
    # avg_frame_rate through duration/time-base rounding even when every frame,
    # timestamp cadence, and r_frame_rate are unchanged.
    rate_text = stream.get("r_frame_rate") or stream.get("avg_frame_rate")
    rate = Fraction(rate_text)
    if rate <= 0:
        raise ValueError(f"invalid frame rate in {path}")
    count_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not count_text or count_text == "N/A" or int(count_text) <= 0:
        raise ValueError(f"could not obtain a positive decoded frame count for {path}")
    return MediaInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=float(rate),
        fps_fraction=f"{rate.numerator}/{rate.denominator}",
        num_frames=int(count_text),
        codec=str(stream.get("codec_name") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
    )


def normalize(
    source: Path,
    destination: Path,
    *,
    source_info: MediaInfo | None = None,
) -> tuple[MediaInfo, str]:
    before = source_info if source_info is not None else probe(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    common = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-map_metadata",
        "-1",
    ]
    if before.codec == "h264" and before.pixel_format in {"yuv420p", "yuvj420p"}:
        command = common + ["-c:v", "copy", "-movflags", "+faststart", str(destination)]
        mode = "h264-remux"
    else:
        command = common + [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "0",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        mode = "h264-crf18"
    _run(command)
    after = probe(destination)
    if (before.width, before.height, before.fps_fraction, before.num_frames) != (
        after.width,
        after.height,
        after.fps_fraction,
        after.num_frames,
    ):
        raise ValueError(f"normalization changed video geometry/timing for {source}")
    if after.codec != "h264" or after.pixel_format not in {"yuv420p", "yuvj420p"}:
        raise ValueError(f"normalized output is not browser-safe H.264 4:2:0: {destination}")
    return after, mode


def normalize_window(
    source: Path,
    destination: Path,
    *,
    start_frame: int,
    end_frame_exclusive: int,
    source_info: MediaInfo | None = None,
) -> tuple[MediaInfo, str]:
    before = source_info if source_info is not None else probe(source)
    if not 0 <= start_frame < end_frame_exclusive <= before.num_frames:
        raise ValueError(
            f"invalid frame window [{start_frame}, {end_frame_exclusive}) "
            f"for {before.num_frames}-frame video {source}"
        )
    expected_frames = end_frame_exclusive - start_frame
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-map_metadata",
            "-1",
            "-vf",
            (
                f"trim=start_frame={start_frame}:end_frame={end_frame_exclusive},"
                "setpts=PTS-STARTPTS"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "0",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    after = probe(destination)
    if (before.width, before.height, before.fps_fraction, expected_frames) != (
        after.width,
        after.height,
        after.fps_fraction,
        after.num_frames,
    ):
        raise ValueError(f"window normalization changed video geometry/timing for {source}")
    if after.codec != "h264" or after.pixel_format not in {"yuv420p", "yuvj420p"}:
        raise ValueError(f"window output is not browser-safe H.264 4:2:0: {destination}")
    return after, "h264-crf18-frame-window"


def assert_complete_decode(path: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ]
    )


def assert_pair_aligned(source: MediaInfo, target: MediaInfo) -> None:
    fields = ("width", "height", "fps_fraction", "num_frames")
    differences = {
        field: (getattr(source, field), getattr(target, field))
        for field in fields
        if getattr(source, field) != getattr(target, field)
    }
    if differences:
        raise ValueError(f"input/target media are not exactly aligned: {differences}")


def audit_pair_decode_and_difference(
    source: Path,
    target: Path,
    *,
    expected_frames: int,
) -> dict[str, object]:
    result = _run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            str(source),
            "-i",
            str(target),
            "-lavfi",
            "psnr=stats_file=-",
            "-f",
            "null",
            "-",
        ]
    )
    pattern = re.compile(r"\bn:(\d+)\s+mse_avg:([0-9.eE+-]+)")
    values = [(int(match.group(1)), float(match.group(2))) for match in pattern.finditer(result.stdout)]
    if len(values) != expected_frames or [item[0] for item in values] != list(
        range(1, expected_frames + 1)
    ):
        raise ValueError(
            f"paired decode produced {len(values)} ordered comparisons, expected {expected_frames}"
        )
    nonzero = sum(value > 0 for _, value in values)
    if nonzero == 0:
        raise ValueError("input and target decoded frames are all identical")
    return {
        "compared_frames": len(values),
        "nonzero_difference_frames": nonzero,
        "mean_mse": sum(value for _, value in values) / len(values),
        "complete_pair_decode": True,
    }


def metadata_media(info: MediaInfo, role: str) -> dict[str, object]:
    return {
        "file": f"{role}_video.mp4",
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "num_frames": info.num_frames,
    }


def media_audit_record(
    path: Path,
    *,
    info: MediaInfo | None = None,
    decode: bool = True,
) -> dict[str, object]:
    if decode:
        assert_complete_decode(path)
    observed = info if info is not None else probe(path)
    return {
        "sha256": sha256_file(path),
        **asdict(observed),
        "complete_decode": decode,
    }
