"""FFmpeg rendering and decoded-RGB gamma checks for Task 615."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from .config import (
    DEFAULT_CONFIG,
    MINIMUM_INPUT_TARGET_RGB_MAE,
    VARIANTS,
    PipelineConfig,
)


class TransformError(RuntimeError):
    pass


# These LUTs deliberately bake an sRGB transfer-function interpretation error
# into decoded RGB code values. Commas are escaped for FFmpeg's filter parser.
_ENCODED_AS_LINEAR = (
    r"if(lte(val/maxval\,0.04045)\,(val/maxval)/12.92\,"
    r"pow(((val/maxval)+0.055)/1.055\,2.4))*maxval"
)
_DOUBLE_ENCODED = (
    r"if(lte(val/maxval\,0.0031308)\,12.92*(val/maxval)\,"
    r"(1.055*pow(val/maxval\,1/2.4)-0.055))*maxval"
)


def _lutrgb(expression: str) -> str:
    return (
        "format=gbrp,"
        f"lutrgb=r='{expression}':g='{expression}':b='{expression}'"
    )


GAMMA_FILTERS = {
    # Gamma-encoded values are decoded to linear light, then mislabeled and
    # displayed as ordinary encoded values. The result is strongly too dark.
    "encoded_as_linear": _lutrgb(_ENCODED_AS_LINEAR),
    # Gamma-encoded values are incorrectly encoded a second time. The result
    # is strongly too bright with lifted midtones.
    "double_encoded": _lutrgb(_DOUBLE_ENCODED),
}


def _run(command: list[str]) -> None:
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode:
        tail = "\n".join(result.stderr.splitlines()[-30:])
        raise TransformError(f"command failed ({result.returncode}): {tail}")


def ffmpeg_identity(ffmpeg: str = "ffmpeg") -> str:
    result = subprocess.run(
        [ffmpeg, "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.splitlines()[0]


def probe_source(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    if len(videos) != 1:
        raise TransformError("source must contain exactly one video stream")
    if any(stream.get("codec_type") == "audio" for stream in streams):
        raise TransformError(
            "source audio violates the frozen silent OpenVid subset contract"
        )
    stream = videos[0]
    try:
        numerator, denominator = stream["avg_frame_rate"].split("/", 1)
        fps = int(numerator) / int(denominator)
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": fps,
            "num_frames": int(stream["nb_read_frames"]),
        }
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise TransformError("source ffprobe result is incomplete") from exc


def extract_member(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
    value = PurePosixPath(member)
    if not member or "\\" in member or value.is_absolute() or ".." in value.parts:
        raise TransformError(f"unsafe ZIP member: {member!r}")
    try:
        info = archive.getinfo(member)
    except KeyError as exc:
        raise TransformError(f"source member missing from archive: {member}") from exc
    if info.is_dir() or not member.lower().endswith(".mp4"):
        raise TransformError(f"source member is not an MP4 file: {member}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info, "r") as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def normalize_source(
    source: Path,
    normalized: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    media = probe_source(source, ffprobe)
    if (
        media["num_frames"] != config.frame_count
        or abs(media["fps"] - config.fps) > 1e-9
        or min(media["width"], media["height"]) < min(config.width, config.height)
    ):
        raise TransformError(f"source violates frozen OpenVid media contract: {media}")
    video_filter = (
        f"trim=start_frame=0:end_frame={config.frame_count},"
        f"setpts=N/({config.fps}*TB),"
        f"scale={config.width}:{config.height}:force_original_aspect_ratio=increase:"
        "flags=lanczos:out_color_matrix=bt709:out_range=tv,"
        f"crop={config.width}:{config.height}:(in_w-{config.width})/2:"
        f"(in_h-{config.height})/2,setsar=1,format=yuv444p"
    )
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            video_filter,
            "-frames:v",
            str(config.frame_count),
            "-r",
            str(config.fps),
            "-fps_mode",
            "cfr",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-g",
            "1",
            "-pix_fmt",
            "yuv444p",
            "-threads:v",
            "1",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            str(normalized),
        ]
    )


def _encode_h264(
    normalized: Path,
    output: Path,
    *,
    video_filter: str,
    ffmpeg: str,
    config: PipelineConfig,
) -> None:
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(normalized),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            video_filter,
            "-frames:v",
            str(config.frame_count),
            "-r",
            str(config.fps),
            "-fps_mode",
            "cfr",
            "-c:v",
            config.video_codec,
            "-preset",
            config.video_preset,
            "-crf",
            str(config.video_crf),
            "-pix_fmt",
            config.video_pixel_format,
            "-threads:v",
            str(config.video_threads),
            "-x264-params",
            (
                "threads=1:lookahead_threads=1:sliced_threads=0:"
                "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off"
            ),
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "24000",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            str(output),
        ]
    )


def render_pair(
    source: Path,
    input_video: Path,
    target_video: Path,
    normalized: Path,
    *,
    variant: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if variant not in VARIANTS:
        raise TransformError(f"unknown transform variant: {variant}")
    normalize_source(
        source,
        normalized,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        config=config,
    )
    _encode_h264(
        normalized,
        target_video,
        video_filter="format=yuv420p",
        ffmpeg=ffmpeg,
        config=config,
    )
    _encode_h264(
        normalized,
        input_video,
        video_filter=f"{GAMMA_FILTERS[variant]},format=yuv420p",
        ffmpeg=ffmpeg,
        config=config,
    )


def _decoded_rgb(
    path: Path,
    *,
    ffmpeg: str,
    config: PipelineConfig,
) -> bytes:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_size = config.width * config.height * 3
    expected = frame_size * config.frame_count
    if len(result.stdout) != expected:
        raise TransformError(
            f"decoded byte count mismatch: {len(result.stdout)} != {expected}"
        )
    return result.stdout


def _srgb_to_linear(value: int) -> int:
    encoded = value / 255
    linear = (
        encoded / 12.92
        if encoded <= 0.04045
        else ((encoded + 0.055) / 1.055) ** 2.4
    )
    return min(255, max(0, round(linear * 255)))


def _linear_to_srgb(value: int) -> int:
    linear = value / 255
    encoded = (
        12.92 * linear
        if linear <= 0.0031308
        else 1.055 * (linear ** (1 / 2.4)) - 0.055
    )
    return min(255, max(0, round(encoded * 255)))


def _expected_rgb(value: int, variant: str) -> int:
    if variant == "encoded_as_linear":
        return _srgb_to_linear(value)
    if variant == "double_encoded":
        return _linear_to_srgb(value)
    raise TransformError(f"unknown transform variant: {variant}")


def audit_gamma_pair(
    input_video: Path,
    target_video: Path,
    *,
    variant: str,
    ffmpeg: str = "ffmpeg",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise TransformError(f"unknown transform variant: {variant}")
    input_rgb = _decoded_rgb(input_video, ffmpeg=ffmpeg, config=config)
    target_rgb = _decoded_rgb(target_video, ffmpeg=ffmpeg, config=config)
    if len(input_rgb) != len(target_rgb) or not input_rgb:
        raise TransformError("decoded Input/Target RGB lengths differ")
    lookup = np.asarray(
        [_expected_rgb(value, variant) for value in range(256)], dtype=np.uint8
    )
    observed = np.frombuffer(input_rgb, dtype=np.uint8)
    clean = np.frombuffer(target_rgb, dtype=np.uint8)
    absolute_difference = 0
    formula_error = 0
    chunk_values = 8 * 1024 * 1024
    for start in range(0, observed.size, chunk_values):
        stop = min(start + chunk_values, observed.size)
        observed_chunk = observed[start:stop].astype(np.int16)
        clean_chunk = clean[start:stop]
        absolute_difference += int(
            np.abs(observed_chunk - clean_chunk.astype(np.int16)).sum(
                dtype=np.uint64
            )
        )
        formula_error += int(
            np.abs(observed_chunk - lookup[clean_chunk].astype(np.int16)).sum(
                dtype=np.uint64
            )
        )
    values = np.arange(256, dtype=np.uint64)
    input_histogram = np.bincount(observed, minlength=256).astype(np.uint64)
    target_histogram = np.bincount(clean, minlength=256).astype(np.uint64)
    input_sum = int(np.dot(input_histogram, values))
    target_sum = int(np.dot(target_histogram, values))
    input_square_sum = int(np.dot(input_histogram, values * values))
    target_square_sum = int(np.dot(target_histogram, values * values))
    input_min = int(observed.min())
    input_max = int(observed.max())
    target_min = int(clean.min())
    target_max = int(clean.max())
    count = observed.size
    direct_mae = absolute_difference / count
    transform_mae = formula_error / count
    input_mean = input_sum / count
    target_mean = target_sum / count
    input_stddev = math.sqrt(max(0.0, input_square_sum / count - input_mean**2))
    target_stddev = math.sqrt(max(0.0, target_square_sum / count - target_mean**2))
    if direct_mae < MINIMUM_INPUT_TARGET_RGB_MAE:
        raise TransformError(
            f"gamma corruption is too weak to form a useful pair: MAE={direct_mae:.4f}"
        )
    if transform_mae > 10.0 or not math.isfinite(transform_mae):
        raise TransformError(
            f"decoded RGB does not match {variant}: MAE={transform_mae:.4f}"
        )
    return {
        "decoded_rgb_values": count,
        "input_mean": round(input_mean, 6),
        "target_mean": round(target_mean, 6),
        "input_stddev": round(input_stddev, 6),
        "target_stddev": round(target_stddev, 6),
        "input_min": input_min,
        "input_max": input_max,
        "target_min": target_min,
        "target_max": target_max,
        "input_target_rgb_mae": round(direct_mae, 6),
        "transform_formula_mae": round(transform_mae, 6),
        "maximum_transform_formula_mae": 10.0,
        "minimum_input_target_rgb_mae": MINIMUM_INPUT_TARGET_RGB_MAE,
        "passed": True,
    }
