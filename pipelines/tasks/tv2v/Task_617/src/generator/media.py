"""FFmpeg/ffprobe helpers for Task_617 media and semantic validation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from typing import Any

from core.base import sha256_bytes, sha256_file

from . import config
from .render import render_frame_bytes


LUMA_DIFFERENCE_THRESHOLD = 5
MIN_CHANGED_LUMA_FRACTION = 0.002
MAX_PAIR_SSIM = 0.999
MAX_EXPECTED_FRAME_MAE = 6.0


def require_executable(name_or_path: str) -> str:
    path = shutil.which(name_or_path)
    if path is not None:
        return path
    candidate = Path(name_or_path)
    if candidate.is_file():
        return str(candidate.resolve())
    raise ValueError(f"required executable is unavailable: {name_or_path}")


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _parse_rate(value: str) -> float:
    fraction = Fraction(value)
    if fraction.denominator == 0:
        raise ValueError(f"invalid video frame rate: {value}")
    return float(fraction)


def probe_video(path: str | Path, *, ffprobe: str = "ffprobe") -> OrderedDict[str, Any]:
    executable = require_executable(ffprobe)
    video_path = Path(path)
    result = _run(
        [
            executable,
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(video_path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [item for item in streams if item.get("codec_type") == "video"]
    audios = [item for item in streams if item.get("codec_type") == "audio"]
    if len(videos) != 1 or audios:
        raise ValueError("media must contain exactly one video stream and no audio")
    stream = videos[0]
    if stream.get("codec_name") != "h264":
        raise ValueError("canonical Task_617 media must use H.264")
    if stream.get("pix_fmt") != "yuv420p":
        raise ValueError("canonical Task_617 media must use yuv420p")
    frames_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frames_text in (None, "N/A"):
        raise ValueError("ffprobe did not report a decoded frame count")
    rate = _parse_rate(stream.get("avg_frame_rate", "0/1"))
    return OrderedDict(
        [
            ("file", video_path.name),
            ("width", int(stream["width"])),
            ("height", int(stream["height"])),
            ("fps", int(rate) if rate.is_integer() else rate),
            ("num_frames", int(frames_text)),
        ]
    )


def assert_video_contract(
    path: str | Path,
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    role: str,
    ffprobe: str = "ffprobe",
) -> OrderedDict[str, Any]:
    observed = probe_video(path, ffprobe=ffprobe)
    expected = OrderedDict(
        [
            ("file", f"{role}_video.mp4"),
            ("width", width),
            ("height", height),
            ("fps", fps),
            ("num_frames", frames),
        ]
    )
    normalized = observed.copy()
    normalized["file"] = expected["file"]
    if normalized != expected:
        raise ValueError(f"{role} media differs from contract: {observed}")
    return expected


def frame_md5(path: str | Path, *, ffmpeg: str = "ffmpeg") -> list[str]:
    executable = require_executable(ffmpeg)
    result = _run(
        [
            executable,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ]
    )
    hashes: list[str] = []
    for line in result.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 6:
            raise ValueError("unexpected framemd5 output")
        hashes.append(fields[-1])
    if not hashes:
        raise ValueError("video decoded to zero frames")
    return hashes


def decoded_gray(path: str | Path, *, ffmpeg: str = "ffmpeg") -> bytes:
    executable = require_executable(ffmpeg)
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    if not result.stdout:
        raise ValueError("video decoded to zero luma bytes")
    return result.stdout


def decoded_rgb_frame(
    path: str | Path,
    frame_index: int,
    *,
    width: int,
    height: int,
    ffmpeg: str = "ffmpeg",
) -> bytes:
    executable = require_executable(ffmpeg)
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    expected_size = width * height * 3
    if len(result.stdout) != expected_size:
        raise ValueError(
            f"decoded frame {frame_index} has {len(result.stdout)} bytes, "
            f"expected {expected_size}"
        )
    return result.stdout


def decoded_luma_stats(payload: bytes) -> dict[str, float]:
    mean = sum(payload) / len(payload)
    variance = sum((value - mean) ** 2 for value in payload) / len(payload)
    if mean <= 3.0 or variance <= 4.0:
        raise ValueError("decoded video appears blank or nearly uniform")
    return {"mean": round(mean, 6), "variance": round(variance, 6)}


def pair_ssim(
    input_path: str | Path,
    target_path: str | Path,
    *,
    ffmpeg: str = "ffmpeg",
) -> float:
    executable = require_executable(ffmpeg)
    result = subprocess.run(
        [
            executable,
            "-hide_banner",
            "-i",
            str(input_path),
            "-i",
            str(target_path),
            "-lavfi",
            "ssim",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    matches = re.findall(r"All:([0-9.]+)", result.stderr)
    if not matches:
        raise ValueError("ffmpeg did not report pair SSIM")
    value = float(matches[-1])
    if not 0.0 <= value <= MAX_PAIR_SSIM:
        raise ValueError(f"Input and Target are too similar (SSIM={value})")
    return value


def sampled_frame_indices(frames: int) -> list[int]:
    return sorted({0, frames // 2, frames - 1})


def validate_rendered_clock(
    path: str | Path,
    *,
    candidate_index: int,
    role: str,
    profile_name: str,
    ffmpeg: str,
) -> dict[str, Any]:
    profile = config.render_profile(profile_name)
    width = int(profile["width"])
    height = int(profile["height"])
    frames = int(profile["frames"])
    results: list[dict[str, Any]] = []
    for frame_index in sampled_frame_indices(frames):
        observed = decoded_rgb_frame(
            path,
            frame_index,
            width=width,
            height=height,
            ffmpeg=ffmpeg,
        )
        expected = render_frame_bytes(
            candidate_index,
            role,  # type: ignore[arg-type]
            frame_index,
            profile_name,
        )
        absolute_error = sum(abs(a - b) for a, b in zip(observed, expected))
        mean_absolute_error = absolute_error / len(expected)
        if mean_absolute_error > MAX_EXPECTED_FRAME_MAE:
            raise ValueError(
                f"{role} frame {frame_index} does not match authoritative clock "
                f"state (MAE={mean_absolute_error:.6f})"
            )
        results.append(
            {
                "frame_index": frame_index,
                "mean_absolute_error": round(mean_absolute_error, 6),
                "expected_rgb_sha256": sha256_bytes(expected),
            }
        )
    return {
        "sampled_frames": results,
        "maximum_allowed_mae": MAX_EXPECTED_FRAME_MAE,
        "status": "PASS",
    }


def compare_counterfactual_pair(
    input_path: str | Path,
    target_path: str | Path,
    *,
    candidate_index: int,
    profile_name: str,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    input_hashes = frame_md5(input_path, ffmpeg=ffmpeg)
    target_hashes = frame_md5(target_path, ffmpeg=ffmpeg)
    if len(input_hashes) != len(target_hashes):
        raise ValueError("Input and Target decoded frame counts differ")
    differing = sum(a != b for a, b in zip(input_hashes, target_hashes))
    if differing != len(input_hashes):
        raise ValueError("every Input/Target frame must encode the requested time shift")
    input_gray = decoded_gray(input_path, ffmpeg=ffmpeg)
    target_gray = decoded_gray(target_path, ffmpeg=ffmpeg)
    if len(input_gray) != len(target_gray):
        raise ValueError("Input and Target decoded luma payloads differ in size")
    changed = sum(
        abs(left - right) > LUMA_DIFFERENCE_THRESHOLD
        for left, right in zip(input_gray, target_gray)
    )
    changed_fraction = changed / len(input_gray)
    if changed_fraction < MIN_CHANGED_LUMA_FRACTION:
        raise ValueError(
            "clock time shift changes too little decoded luma: "
            f"{changed_fraction:.6f}"
        )
    return {
        "decoded_frame_count": len(input_hashes),
        "differing_decoded_frames": differing,
        "decoded_luma": {
            "input": decoded_luma_stats(input_gray),
            "target": decoded_luma_stats(target_gray),
        },
        "input_target_ssim": pair_ssim(input_path, target_path, ffmpeg=ffmpeg),
        "luma_difference_threshold": LUMA_DIFFERENCE_THRESHOLD,
        "changed_luma_fraction": round(changed_fraction, 6),
        "minimum_changed_luma_fraction": MIN_CHANGED_LUMA_FRACTION,
        "semantic_render": {
            "input": validate_rendered_clock(
                input_path,
                candidate_index=candidate_index,
                role="input",
                profile_name=profile_name,
                ffmpeg=ffmpeg,
            ),
            "target": validate_rendered_clock(
                target_path,
                candidate_index=candidate_index,
                role="target",
                profile_name=profile_name,
                ffmpeg=ffmpeg,
            ),
        },
        "input_sha256": sha256_file(input_path),
        "target_sha256": sha256_file(target_path),
        "status": "PASS",
    }
