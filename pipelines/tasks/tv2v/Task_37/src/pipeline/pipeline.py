"""Deterministic real long-horizon plant future-state V2V pipeline."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from PIL import Image, ImageOps

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .continuity import (
    FIXED_CROWN_RADIUS,
    FIXED_CROWN_SEARCH_RADIUS_X,
    FIXED_CROWN_SEARCH_RADIUS_Y,
    MIN_INPUT_GREEN_HITS,
    MIN_FIXED_CROWN_INPUT_GREEN_HITS,
    MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    MIN_TARGET_GREEN_HITS,
    MIN_TARGET_GREEN_RETENTION,
    CONTINUITY_SCHEMA,
    PROFILE_ANCHOR_METHOD,
    PROFILE_MATCH_RADIUS,
    measure_encoded_continuity,
    measure_pot_slot_continuity,
    profile_for_release,
)
from .config import (
    ALLOWED_RECORDED_CONDITIONS,
    ALLOWED_PROMPT_CROPS,
    ALLOWED_REGIME_TYPES,
    FINAL_SAMPLE_COUNT,
    CHRONOMAGIC_SAMPLE_COUNT,
    CHRONOMAGIC_AUDITED_SAMPLE_COUNT,
    FPS,
    HEIGHT,
    MAX_BLACK_FRACTION,
    MAX_FULL_SSIM,
    MAX_GERMPRED_ADJACENT_CENTER_SHIFT,
    MAX_GERMPRED_INPUT_FIRST_GERMINATED_COUNT,
    MAX_HORTI_INPUT_FIRST_GREEN_FRACTION,
    MAX_INPUT_FIRST_GREEN_FRACTION,
    MAX_MEAN_LUMA,
    MAX_SIDE_SSIM,
    MAX_WHITE_FRACTION,
    MIN_FULL_MAD,
    MIN_FULL_GREEN_DELTA,
    MIN_FULL_GREEN_RATIO,
    MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT,
    MIN_GERMPRED_PROMPT_DAYS,
    MIN_GERMPRED_TARGET_FIRST_TO_INPUT_LAST_AREA_RATIO,
    MIN_GERMPRED_TARGET_LAST_TO_INPUT_LAST_AREA_RATIO,
    MIN_GERMPRED_TARGET_GERMINATED_COUNT,
    MIN_FULL_SPAN_SECONDS,
    MIN_MUNG_FULL_MAD,
    MIN_ENDPOINT_GREEN_DELTA,
    MIN_MEAN_LUMA,
    MIN_PROMPT_DAYS,
    MIN_SIDE_MAD,
    MIN_SIDE_SPAN_SECONDS,
    NUM_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_PREFIX,
    TARGET_SAMPLE_COUNT,
    ZERO_EXCEPTION_BASE_SAMPLE_COUNT,
    VISIBLE_BASE_SAMPLE_COUNT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)


FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
INVENTORY_SCHEMA = "task37-recorded-regime-source-inventory/12"
SOURCE_FRAME_POLICY = (
    "24 distinct chronological real RGB Input observations followed by 24 later distinct "
    "chronological real RGB Target observations from the same fixed camera, plant region, "
    "containers, and occupied pot slots, including lossless frame materializations from "
    "versioned real time-lapse originals; every effective Input requires a recognizable "
    "sprout, root, crown, or seedling and pre-emergence, bare-soil, or seed-only Inputs are "
    "forbidden without exception; "
    "prediction horizon is at least two recorded days except for annotation-proven GermPred "
    "sequences, whose horizon is at least one rounded recorded day; no pot may be added, "
    "removed, or moved and no visible Input plant region may disappear; no selected Raw frame, "
    "byte identity, decoded identity, or source-video frame ordinal is reused"
)
QUALITY_KEYS = ("mean_luma", "black_fraction", "white_fraction")
SAMPLE_QUALITY_KEYS = (
    "input_first_last_ssim",
    "input_first_last_mad",
    "target_first_last_ssim",
    "target_first_last_mad",
    "full_first_last_ssim",
    "full_first_last_mad",
)
SEMANTIC_QUALITY_KEYS = (
    "input_first_green_fraction",
    "input_last_green_fraction",
    "target_first_green_fraction",
    "target_last_green_fraction",
    "boundary_green_delta",
    "boundary_green_ratio",
    "full_green_delta",
    "full_green_ratio",
)
CONTINUITY_QUALITY_KEYS = (
    "schema",
    "analysis_width",
    "analysis_height",
    "profile",
    "anchor_method",
    "match_radius",
    "minimum_input_green_hits",
    "minimum_target_green_hits",
    "minimum_target_green_retention",
    "fixed_crown_search_radius_x",
    "fixed_crown_search_radius_y",
    "fixed_crown_radius",
    "minimum_fixed_crown_input_green_hits",
    "minimum_fixed_crown_target_green_hits",
    "input_occupied_region_count",
    "matched_input_region_count",
    "unmatched_input_region_count",
    "pot_layout_mismatch_count",
    "pot_layout_mismatches",
    "unmatched_input_regions",
    "grid_definition",
    "status",
)


class FrameDecodeError(ValueError):
    """A source frame could not be decoded for deterministic quality checks."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames",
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
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    if int(denominator) == 0:
        raise ValueError(f"invalid frame rate: {path}")
    return {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(stream["nb_frames"]),
    }


def _probe_image(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height",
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
    if len(streams) != 1:
        raise ValueError(f"expected one image stream: {path}")
    stream = streams[0]
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def _full_decode(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "null", "-"],
        check=True,
    )


def _decoded_frame_hashes(path: Path) -> list[str]:
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return [
        line.rsplit(",", 1)[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


def _gray_pixels(path: Path) -> bytes:
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-vf",
                (
                    "scale=128:72:force_original_aspect_ratio=decrease:flags=area,"
                    "pad=128:72:(ow-iw)/2:(oh-ih)/2:color=black,format=gray"
                ),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        raise FrameDecodeError(f"grayscale decode failed: {path}") from error
    if len(result.stdout) != 128 * 72:
        raise FrameDecodeError(f"unexpected grayscale decode length: {path}")
    return result.stdout


def _gray_pixels_pillow(path: Path) -> bytes:
    """Reproduce the frozen lossless-Common-frame ingest quality transform."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    scale = min(128 / image.width, 72 / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BOX).convert("L")
    canvas = Image.new("L", (128, 72), 0)
    canvas.paste(resized, ((128 - width) // 2, (72 - height) // 2))
    return canvas.tobytes()


def _normalized_crop_image(path: Path, crop_box: list[int]) -> Image.Image:
    if (
        not isinstance(crop_box, list)
        or len(crop_box) != 4
        or not all(isinstance(value, int) for value in crop_box)
        or not (0 <= crop_box[0] < crop_box[2] <= WIDTH)
        or not (0 <= crop_box[1] < crop_box[3] <= HEIGHT)
    ):
        raise ValueError("source crop_box is invalid")
    with Image.open(path) as opened:
        normalized = opened.convert("RGB").resize(
            (WIDTH, HEIGHT), Image.Resampling.BOX
        )
    return normalized.crop(tuple(crop_box))


def _gray_pixels_for_crop(path: Path, crop_box: list[int]) -> bytes:
    image = _normalized_crop_image(path, crop_box)
    scale = min(128 / image.width, 72 / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BOX).convert("L")
    canvas = Image.new("L", (128, 72), 0)
    canvas.paste(resized, ((128 - width) // 2, (72 - height) // 2))
    return canvas.tobytes()


def _green_fraction_for_crop(path: Path, crop_box: list[int]) -> float:
    pixels = _normalized_crop_image(path, crop_box).tobytes()
    selected = 0
    for offset in range(0, len(pixels), 3):
        red, green, blue = pixels[offset : offset + 3]
        if (
            green > 35
            and 2 * green - red - blue > 18
            and green > red * 1.04
            and green > blue * 1.04
        ):
            selected += 1
    return selected / (len(pixels) // 3)


def _green_fraction(path: Path) -> float:
    """Measure a deterministic excess-green fraction on a fixed-size RGB decode."""
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-vf",
                "scale=256:144:flags=area,format=rgb24",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        raise FrameDecodeError(f"RGB decode failed: {path}") from error
    expected = 256 * 144 * 3
    if len(result.stdout) != expected:
        raise FrameDecodeError(f"unexpected RGB decode length: {path}")
    selected = 0
    pixels = result.stdout
    for offset in range(0, expected, 3):
        red, green, blue = pixels[offset : offset + 3]
        if (
            green > 35
            and 2 * green - red - blue > 18
            and green > red * 1.04
            and green > blue * 1.04
        ):
            selected += 1
    return selected / (256 * 144)


def _pixel_quality(pixels: bytes) -> dict[str, Any]:
    count = len(pixels)
    return {
        "decoded_pixel_sha256": hashlib.sha256(pixels).hexdigest(),
        "mean_luma": round(sum(pixels) / count, 6),
        "black_fraction": round(sum(value <= 16 for value in pixels) / count, 8),
        "white_fraction": round(sum(value >= 250 for value in pixels) / count, 8),
    }


def _mad(first: bytes, last: bytes) -> float:
    if len(first) != len(last) or not first:
        raise ValueError("pixel arrays must be non-empty and equal-length")
    return round(sum(abs(a - b) for a, b in zip(first, last, strict=True)) / len(first), 6)


def _ssim(first: bytes, last: bytes) -> float:
    if len(first) != len(last) or not first:
        raise ValueError("pixel arrays must be non-empty and equal-length")
    count = len(first)
    mean_a = sum(first) / count
    mean_b = sum(last) / count
    variance_a = sum((value - mean_a) ** 2 for value in first) / count
    variance_b = sum((value - mean_b) ** 2 for value in last) / count
    covariance = sum(
        (a - mean_a) * (b - mean_b) for a, b in zip(first, last, strict=True)
    ) / count
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    denominator = (mean_a**2 + mean_b**2 + c1) * (variance_a + variance_b + c2)
    if denominator == 0:
        return 1.0
    return round(
        ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)) / denominator,
        8,
    )


def compute_sample_quality(
    input_paths: list[Path], target_paths: list[Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    if len(input_paths) != NUM_FRAMES or len(target_paths) != NUM_FRAMES:
        raise ValueError("quality computation requires exact 24+24 frames")
    input_pixels = [_gray_pixels(path) for path in input_paths]
    target_pixels = [_gray_pixels(path) for path in target_paths]
    input_quality = [_pixel_quality(pixels) for pixels in input_pixels]
    target_quality = [_pixel_quality(pixels) for pixels in target_pixels]
    sample_quality = {
        "input_first_last_ssim": _ssim(input_pixels[0], input_pixels[-1]),
        "input_first_last_mad": _mad(input_pixels[0], input_pixels[-1]),
        "target_first_last_ssim": _ssim(target_pixels[0], target_pixels[-1]),
        "target_first_last_mad": _mad(target_pixels[0], target_pixels[-1]),
        "full_first_last_ssim": _ssim(input_pixels[0], target_pixels[-1]),
        "full_first_last_mad": _mad(input_pixels[0], target_pixels[-1]),
    }
    return input_quality, target_quality, sample_quality


def _parse_timestamp(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an ISO date or datetime")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO date or datetime") from error


def _capture_position(frame: dict[str, Any], *, role: str) -> tuple[datetime, int]:
    timestamp = _parse_timestamp(frame.get("capture_timestamp"), field=f"{role} timestamp")
    capture_order = frame.get("capture_order")
    if not isinstance(capture_order, int) or capture_order < 0:
        raise ValueError(f"{role} capture_order must be a non-negative integer")
    return timestamp, capture_order


def _safe_relative(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} is missing")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must remain below Raw root")
    return value


def _validate_object_record(value: Any, *, field: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    _safe_relative(value.get("relative_key"), field=f"{field} relative_key")
    if not isinstance(value.get("bytes"), int) or value["bytes"] <= 0:
        raise ValueError(f"{field} byte size is invalid")
    if not isinstance(value.get("sha256"), str) or len(value["sha256"]) != 64:
        raise ValueError(f"{field} SHA-256 is invalid")
    if not isinstance(value.get("version_id"), str) or not value["version_id"]:
        raise ValueError(f"{field} VersionId is missing")


def _validate_quality(value: Any, *, field: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{field} quality record is missing")
    if not isinstance(value.get("decoded_pixel_sha256"), str) or len(
        value["decoded_pixel_sha256"]
    ) != 64:
        raise ValueError(f"{field} decoded pixel SHA-256 is invalid")
    for key in QUALITY_KEYS:
        if not isinstance(value.get(key), (int, float)) or not math.isfinite(value[key]):
            raise ValueError(f"{field} {key} is invalid")
    if not MIN_MEAN_LUMA <= value["mean_luma"] <= MAX_MEAN_LUMA:
        raise ValueError(f"{field} mean luma is outside the frozen range")
    if not 0 <= value["black_fraction"] <= MAX_BLACK_FRACTION:
        raise ValueError(f"{field} black fraction is outside the frozen range")
    if not 0 <= value["white_fraction"] <= MAX_WHITE_FRACTION:
        raise ValueError(f"{field} white fraction is outside the frozen range")


def _validate_frame_record(
    frame: Any,
    *,
    role: str,
    release_id: str,
    sequence_id: str,
    raw_camera_region: str,
) -> tuple[datetime, int]:
    if not isinstance(frame, dict):
        raise ValueError(f"{role} frame record must be an object")
    relative_key = _safe_relative(frame.get("relative_key"), field=f"{role} frame key")
    if Path(relative_key).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"{role} frame key must identify JPEG or PNG")
    archive_member = frame.get("archive_member")
    if not isinstance(archive_member, str) or not archive_member:
        raise ValueError(f"{role} archive member is missing")
    if frame.get("release_id") != release_id:
        raise ValueError(f"{role} frame release identity mismatch")
    if (
        frame.get("sequence_id") != sequence_id
        or frame.get("camera_region") != raw_camera_region
    ):
        raise ValueError(f"{role} frame leaves the fixed camera/plant-region sequence")
    if not isinstance(frame.get("bytes"), int) or frame["bytes"] <= 0:
        raise ValueError(f"{role} frame byte size is invalid")
    if not isinstance(frame.get("sha256"), str) or len(frame["sha256"]) != 64:
        raise ValueError(f"{role} frame SHA-256 is invalid")
    if not isinstance(frame.get("version_id"), str) or not frame["version_id"]:
        raise ValueError(f"{role} frame VersionId is missing")
    if not isinstance(frame.get("width"), int) or frame["width"] <= 0:
        raise ValueError(f"{role} frame width is invalid")
    if not isinstance(frame.get("height"), int) or frame["height"] <= 0:
        raise ValueError(f"{role} frame height is invalid")
    quality_method = frame.get("quality_method", "ffmpeg-area-gray-v1")
    if quality_method not in {
        "ffmpeg-area-gray-v1",
        "pillow-box-gray-v1",
        "pillow-box-gray-still-v1",
    }:
        raise ValueError(f"{role} frame quality method is unsupported")
    if quality_method == "pillow-box-gray-v1":
        if (
            not isinstance(frame.get("source_frame_index"), int)
            or frame["source_frame_index"] < 0
            or not isinstance(frame.get("source_decoded_rgb_sha256"), str)
            or len(frame["source_decoded_rgb_sha256"]) != 64
        ):
            raise ValueError(f"{role} lossless video-frame provenance is incomplete")
    _validate_quality(frame.get("quality"), field=role)
    return _capture_position(frame, role=role)


def _source_sort_key(source: dict[str, Any]) -> tuple[int, str, str, int]:
    return (
        int(source["source_priority"]),
        source["sequence_id"],
        source["input_frames"][0]["capture_timestamp"],
        int(source["source_block_index"]),
    )


def _validate_sample_quality(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != set(SAMPLE_QUALITY_KEYS):
        raise ValueError("sample quality metrics are incomplete")
    if not all(isinstance(value[key], (int, float)) and math.isfinite(value[key]) for key in value):
        raise ValueError("sample quality metric is invalid")
    if value["input_first_last_ssim"] >= MAX_SIDE_SSIM:
        raise ValueError("Input fails the frozen non-static SSIM threshold")
    if value["input_first_last_mad"] < MIN_SIDE_MAD:
        raise ValueError("Input fails the frozen non-static MAD threshold")
    if value["target_first_last_ssim"] >= MAX_SIDE_SSIM:
        raise ValueError("Target fails the frozen non-static SSIM threshold")
    if value["target_first_last_mad"] < MIN_SIDE_MAD:
        raise ValueError("Target fails the frozen non-static MAD threshold")
    if value["full_first_last_ssim"] >= MAX_FULL_SSIM:
        raise ValueError("sample fails the frozen full-span SSIM threshold")
    if value["full_first_last_mad"] < MIN_FULL_MAD:
        raise ValueError("sample fails the frozen full-span MAD threshold")


def _validate_semantic_quality(
    value: Any,
    *,
    profile: str,
    sample_quality: dict[str, Any],
    horti: bool = False,
) -> None:
    if not isinstance(value, dict) or set(value) != set(SEMANTIC_QUALITY_KEYS):
        raise ValueError("semantic growth metrics are incomplete")
    if not all(isinstance(value[key], (int, float)) and math.isfinite(value[key]) for key in value):
        raise ValueError("semantic growth metric is invalid")
    for key in (
        "input_first_green_fraction",
        "input_last_green_fraction",
        "target_first_green_fraction",
        "target_last_green_fraction",
    ):
        if not 0 <= value[key] <= 1:
            raise ValueError("semantic green fraction is outside [0,1]")
    if profile == "annotation-germination-growth-v1":
        return
    if profile == "continuous-visible-growth-v1":
        if value["input_first_green_fraction"] < 0.01:
            raise ValueError("continuous Input lacks a visible green plant region")
        if value["target_last_green_fraction"] < value["input_first_green_fraction"] * 0.8:
            raise ValueError("continuous Target does not retain the visible plant region")
        return
    maximum_input = (
        MAX_HORTI_INPUT_FIRST_GREEN_FRACTION
        if horti
        else MAX_INPUT_FIRST_GREEN_FRACTION
    )
    if value["input_first_green_fraction"] > maximum_input:
        raise ValueError("Input does not begin in the frozen early-growth range")
    if profile == "side-view-germination-visual-change-v1":
        if sample_quality["full_first_last_mad"] < MIN_MUNG_FULL_MAD:
            raise ValueError("side-view germination Target lacks the frozen visual change")
        return
    if profile != "excess-green-growth-v2":
        raise ValueError("semantic growth profile is unsupported")
    if value["full_green_delta"] < MIN_FULL_GREEN_DELTA:
        raise ValueError("Target does not meet the frozen visible-growth delta")
    if value["full_green_ratio"] < MIN_FULL_GREEN_RATIO:
        raise ValueError("Target does not meet the frozen visible-growth ratio")
    if (
        value["target_last_green_fraction"]
        - value["input_last_green_fraction"]
        < MIN_ENDPOINT_GREEN_DELTA
    ):
        raise ValueError("Target endpoint regresses from the final Input capture")


def _validate_continuity_quality(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != set(CONTINUITY_QUALITY_KEYS):
        raise ValueError("pot-slot continuity metrics are incomplete")
    if value["schema"] != CONTINUITY_SCHEMA:
        raise ValueError("pot-slot continuity schema drifted")
    for key in (
        "analysis_width",
        "analysis_height",
        "match_radius",
        "input_occupied_region_count",
        "matched_input_region_count",
        "unmatched_input_region_count",
        "pot_layout_mismatch_count",
    ):
        if not isinstance(value[key], int) or value[key] < 0:
            raise ValueError(f"pot-slot continuity {key} is invalid")
    if value["profile"] not in PROFILE_MATCH_RADIUS:
        raise ValueError("pot-slot continuity profile is invalid")
    if value["anchor_method"] != PROFILE_ANCHOR_METHOD[value["profile"]]:
        raise ValueError("pot-slot continuity anchor method drifted")
    expected_radius = (
        FIXED_CROWN_RADIUS
        if value["profile"]
        in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}
        else PROFILE_MATCH_RADIUS[value["profile"]]
    )
    if value["match_radius"] != expected_radius:
        raise ValueError("pot-slot continuity match radius drifted")
    if value["minimum_input_green_hits"] != MIN_INPUT_GREEN_HITS:
        raise ValueError("pot-slot Input green floor drifted")
    if value["minimum_target_green_hits"] != MIN_TARGET_GREEN_HITS:
        raise ValueError("pot-slot Target green floor drifted")
    if value["fixed_crown_search_radius_x"] != FIXED_CROWN_SEARCH_RADIUS_X:
        raise ValueError("fixed-pot crown horizontal search radius drifted")
    if value["fixed_crown_search_radius_y"] != FIXED_CROWN_SEARCH_RADIUS_Y:
        raise ValueError("fixed-pot crown vertical search radius drifted")
    if value["fixed_crown_radius"] != FIXED_CROWN_RADIUS:
        raise ValueError("fixed-pot crown match radius drifted")
    if (
        value["minimum_fixed_crown_input_green_hits"]
        != MIN_FIXED_CROWN_INPUT_GREEN_HITS
    ):
        raise ValueError("fixed-pot Input crown green floor drifted")
    if (
        value["minimum_fixed_crown_target_green_hits"]
        != MIN_FIXED_CROWN_TARGET_GREEN_HITS
    ):
        raise ValueError("fixed-pot Target crown green floor drifted")
    if not math.isclose(
        value["minimum_target_green_retention"],
        MIN_TARGET_GREEN_RETENTION,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("pot-slot Target green retention drifted")
    if value["status"] != "PASS":
        raise ValueError("pot-slot continuity audit did not pass")
    if value["input_occupied_region_count"] <= 0:
        raise ValueError("pot-slot continuity found no visible Input plant region")
    if (
        value["matched_input_region_count"] + value["unmatched_input_region_count"]
        != value["input_occupied_region_count"]
    ):
        raise ValueError("pot-slot continuity region accounting differs")
    if value["unmatched_input_region_count"] != 0:
        raise ValueError("one or more occupied pot/plant regions disappear or move")
    if value["pot_layout_mismatch_count"] != 0:
        raise ValueError("one or more pots were added, removed, or moved")
    if value["pot_layout_mismatches"] != [] or value["unmatched_input_regions"] != []:
        raise ValueError("passing continuity metrics retain failure findings")
    grid = value["grid_definition"]
    if value["profile"] in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}:
        if not isinstance(grid, dict) or set(grid) not in (
            {
                "centers",
                "input_pot_layout",
                "target_pot_layout",
                "input_pot_count",
                "target_pot_count",
                "input_plant_layout",
                "target_plant_layout",
                "input_plant_count",
                "target_plant_count",
            },
            {
                "centers",
                "input_pot_layout",
                "target_pot_layout",
                "input_pot_count",
                "target_pot_count",
                "input_plant_layout",
                "target_plant_layout",
                "input_plant_count",
                "target_plant_count",
                "marker_layout_available",
            },
        ):
            raise ValueError("fixed-pot continuity grid is invalid")
        if (
            not isinstance(grid["centers"], list)
            or len(grid["centers"]) != 20
            or not all(isinstance(center, list) and len(center) == 2 for center in grid["centers"])
            or grid["input_pot_layout"] != grid["target_pot_layout"]
            or len(grid["input_pot_layout"]) != 20
            or not all(isinstance(item, bool) for item in grid["input_pot_layout"])
            or grid["input_pot_count"] != sum(grid["input_pot_layout"])
            or grid["target_pot_count"] != sum(grid["target_pot_layout"])
            or len(grid["input_plant_layout"]) != 20
            or not all(isinstance(item, bool) for item in grid["input_plant_layout"])
            or grid["input_plant_layout"] != grid["target_plant_layout"]
            or grid["input_plant_count"] != sum(grid["input_plant_layout"])
            or grid["target_plant_count"] != sum(grid["target_plant_layout"])
        ):
            raise ValueError("fixed-pot layout accounting differs")
        if value["profile"] == "hoyer-fixed-pot-tray" and not isinstance(
            grid.get("marker_layout_available"), bool
        ):
            raise ValueError("Hoyer marker-layout evidence is missing")
    elif grid is not None:
        raise ValueError("non-grid profile unexpectedly carries a fixed-pot grid")


def _validate_germpred_capacity_evidence(value: Any) -> None:
    if not isinstance(value, dict) or value.get("status") != "PASS":
        raise ValueError("GermPred capacity evidence is missing or did not pass")
    if value.get("reasons") != [] or value.get("object_count_all_frames") != 10:
        raise ValueError("GermPred sequence does not retain all ten annotated seeds")
    if not isinstance(value.get("germination_labels_monotonic"), bool):
        raise ValueError("GermPred germination label audit is missing")
    if value.get("input_seed_centers_retained_in_target_boxes") is not True:
        raise ValueError("GermPred Input seed identity is not retained at Target")
    maximum_shift = value.get("max_adjacent_object_center_shift_pixels")
    if (
        not isinstance(maximum_shift, (int, float))
        or not math.isfinite(maximum_shift)
        or maximum_shift > MAX_GERMPRED_ADJACENT_CENTER_SHIFT
    ):
        raise ValueError("GermPred annotation order is not temporally stable")
    counts = value.get("germinated_counts")
    if not isinstance(counts, dict) or set(counts) != {
        "input_first",
        "input_last",
        "target_first",
        "target_last",
    }:
        raise ValueError("GermPred germination counts are incomplete")
    if (
        not MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT
        <= counts["input_first"]
        <= MAX_GERMPRED_INPUT_FIRST_GERMINATED_COUNT
        or counts["target_last"] < MIN_GERMPRED_TARGET_GERMINATED_COUNT
        or counts["target_last"] < counts["input_last"]
    ):
        raise ValueError("GermPred endpoints do not show visible-sprout-to-later growth")
    areas = value.get("annotation_box_area")
    if (
        not isinstance(areas, dict)
        or not isinstance(
            areas.get("target_first_to_input_last_ratio"), (int, float)
        )
        or not math.isfinite(areas["target_first_to_input_last_ratio"])
        or areas["target_first_to_input_last_ratio"]
        < MIN_GERMPRED_TARGET_FIRST_TO_INPUT_LAST_AREA_RATIO
        or not isinstance(
            areas.get("target_last_to_input_last_ratio"), (int, float)
        )
        or not math.isfinite(areas["target_last_to_input_last_ratio"])
        or areas["target_last_to_input_last_ratio"]
        < MIN_GERMPRED_TARGET_LAST_TO_INPUT_LAST_AREA_RATIO
    ):
        raise ValueError("GermPred Target lacks the frozen post-sprout growth ratio")
    window = value.get("selected_window")
    if (
        not isinstance(window, dict)
        or not isinstance(window.get("input_first_ordinal"), int)
        or window.get("input_last_ordinal") != window["input_first_ordinal"] + 23
        or window.get("target_first_ordinal") != 74
        or window.get("target_last_ordinal") != 97
    ):
        raise ValueError("GermPred visible-sprout window is incomplete")


def _load_inventory(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("unexpected source inventory schema")
    if value.get("status") != "frozen":
        raise ValueError("source inventory is not frozen")
    if value.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source inventory task identity mismatch")
    if value.get("raw_prefix") != RAW_PREFIX:
        raise ValueError("source inventory Raw prefix mismatch")
    if value.get("frame_policy") != SOURCE_FRAME_POLICY:
        raise ValueError("source inventory frame policy mismatch")
    if value.get("expected_count") != TARGET_SAMPLE_COUNT:
        raise ValueError("source inventory must contain exactly 1,000 samples")
    if value.get("target_count") != TARGET_SAMPLE_COUNT:
        raise ValueError("source inventory target_count differs from the frozen cohort")
    if value.get("selected_raw_frame_count") != TARGET_SAMPLE_COUNT * NUM_FRAMES * 2:
        raise ValueError("source inventory selected Raw frame count is invalid")
    if not isinstance(value.get("candidate_count"), int) or value["candidate_count"] < TARGET_SAMPLE_COUNT:
        raise ValueError("source inventory candidate count is invalid")
    if value.get("semantic_policy") != {
        "minimum_prompt_days": MIN_PROMPT_DAYS,
        "minimum_germpred_prompt_days": MIN_GERMPRED_PROMPT_DAYS,
        "maximum_input_first_green_fraction": MAX_INPUT_FIRST_GREEN_FRACTION,
        "maximum_horti_input_first_green_fraction": MAX_HORTI_INPUT_FIRST_GREEN_FRACTION,
        "minimum_full_green_delta": MIN_FULL_GREEN_DELTA,
        "minimum_full_green_ratio": MIN_FULL_GREEN_RATIO,
        "minimum_endpoint_green_delta": MIN_ENDPOINT_GREEN_DELTA,
        "minimum_germpred_input_first_germinated_count": MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT,
        "maximum_germpred_input_first_germinated_count": MAX_GERMPRED_INPUT_FIRST_GERMINATED_COUNT,
        "minimum_germpred_target_germinated_count": MIN_GERMPRED_TARGET_GERMINATED_COUNT,
        "minimum_germpred_target_first_to_input_last_area_ratio": MIN_GERMPRED_TARGET_FIRST_TO_INPUT_LAST_AREA_RATIO,
        "minimum_germpred_target_last_to_input_last_area_ratio": MIN_GERMPRED_TARGET_LAST_TO_INPUT_LAST_AREA_RATIO,
        "maximum_germpred_adjacent_center_shift": MAX_GERMPRED_ADJACENT_CENTER_SHIFT,
        "ranking": (
            "maximum-cardinality frame-disjoint selection under all hard floors, then maximum "
            "visible-growth score within each fixed-camera sequence; freeze in source/sequence/time order"
        ),
    }:
        raise ValueError("source inventory semantic policy drifted")
    if value.get("continuity_policy") != {
        "schema": CONTINUITY_SCHEMA,
        "endpoint_pair": "final Input capture to final Target capture",
        "scope": "all 1,000 selected samples",
        "selection": (
            "fixed plant/pot identity evidence for tray sources, single-versioned-video "
            "observation continuity for Commons sources, and stable per-seed annotation "
            "identity within one fixed GermPred petri-dish sequence"
        ),
        "profile_match_radius": PROFILE_MATCH_RADIUS,
        "profile_anchor_method": PROFILE_ANCHOR_METHOD,
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    }:
        raise ValueError("source inventory continuity policy drifted")
    candidate_audit = value.get("candidate_audit")
    if not isinstance(candidate_audit, dict):
        raise ValueError("source inventory candidate audit record is missing")
    if candidate_audit.get("schema") != "task37-semantic-growth-repair-candidate-audit/1":
        raise ValueError("source inventory candidate audit schema is invalid")
    if candidate_audit.get("candidate_count") != value["candidate_count"]:
        raise ValueError("source inventory candidate audit count differs")
    if not isinstance(candidate_audit.get("bytes"), int) or candidate_audit["bytes"] <= 0:
        raise ValueError("source inventory candidate audit byte size is invalid")
    if not isinstance(candidate_audit.get("sha256"), str) or len(candidate_audit["sha256"]) != 64:
        raise ValueError("source inventory candidate audit SHA-256 is invalid")
    if candidate_audit.get("path") != "config/semantic_growth_repair_audit.json":
        raise ValueError("source inventory candidate audit path is invalid")
    if (
        candidate_audit.get("selected_count") != TARGET_SAMPLE_COUNT
        or candidate_audit.get("selected_nonhorti_count") != 983
        or candidate_audit.get("selected_horti_count") != 17
        or candidate_audit.get("selected_raw_frame_count")
        != TARGET_SAMPLE_COUNT * NUM_FRAMES * 2
        or candidate_audit.get("audited_selected_count") != TARGET_SAMPLE_COUNT
    ):
        raise ValueError("source inventory candidate audit selected count differs")
    if (
        not isinstance(candidate_audit.get("strict_pass_count"), int)
        or candidate_audit["strict_pass_count"] < TARGET_SAMPLE_COUNT
    ):
        raise ValueError("source inventory strict candidate count is invalid")
    pre_repair_audit = candidate_audit.get("pre_repair_semantic_audit")
    if not isinstance(pre_repair_audit, dict) or pre_repair_audit.get(
        "path"
    ) != "config/pre_repair_semantic_growth_audit.json":
        raise ValueError("pre-repair semantic audit record is invalid")
    if (
        pre_repair_audit.get("schema") != "task37-pre-repair-semantic-growth-audit/1"
        or pre_repair_audit.get("sample_count") != TARGET_SAMPLE_COUNT
        or pre_repair_audit.get("fail_count") != 42
        or pre_repair_audit.get("one_day_sample_count") != 28
        or pre_repair_audit.get("one_day_fail_count") != 28
    ):
        raise ValueError("pre-repair semantic audit coverage differs")
    pre_repair_path = path.parent.parent / pre_repair_audit["path"]
    if (
        not pre_repair_path.is_file()
        or pre_repair_path.stat().st_size != pre_repair_audit.get("bytes")
        or _sha256(pre_repair_path) != pre_repair_audit.get("sha256")
    ):
        raise ValueError("pre-repair semantic audit artifact drifted")
    candidate_audit_path = path.parent.parent / candidate_audit["path"]
    if not candidate_audit_path.is_file():
        raise ValueError("source inventory candidate audit artifact is missing")
    if candidate_audit_path.stat().st_size != candidate_audit["bytes"]:
        raise ValueError("source inventory candidate audit byte size drifted")
    if _sha256(candidate_audit_path) != candidate_audit["sha256"]:
        raise ValueError("source inventory candidate audit SHA-256 drifted")
    candidate_payload = json.loads(candidate_audit_path.read_text(encoding="utf-8"))
    if (
        candidate_payload.get("schema") != candidate_audit["schema"]
        or candidate_payload.get("status") != "PASS"
        or candidate_payload.get("semantic_policy") != value["semantic_policy"]
        or candidate_payload.get("candidate_count") != value["candidate_count"]
        or candidate_payload.get("strict_pass_count")
        != candidate_audit["strict_pass_count"]
        or candidate_payload.get("selected_count") != TARGET_SAMPLE_COUNT
        or candidate_payload.get("selected_raw_frame_count")
        != TARGET_SAMPLE_COUNT * NUM_FRAMES * 2
    ):
        raise ValueError("source inventory candidate audit payload drifted")

    identity_audit = value.get("identity_repair_audit")
    if not isinstance(identity_audit, dict):
        raise ValueError("source inventory identity repair audit is missing")
    if (
        identity_audit.get("schema")
        != "task37-semantic-continuity-repair-candidate-audit/3"
        or identity_audit.get("path") != "config/continuity_repair_audit.json"
        or identity_audit.get("original_selected_count") != TARGET_SAMPLE_COUNT
        or identity_audit.get("selected_count") != TARGET_SAMPLE_COUNT
        or identity_audit.get("original_continuity_audit", {}).get("path")
        != "config/pre_repair_identity_continuity_audit.json"
    ):
        raise ValueError("source inventory identity repair audit record is invalid")
    if (
        not isinstance(identity_audit.get("bytes"), int)
        or identity_audit["bytes"] <= 0
        or not isinstance(identity_audit.get("sha256"), str)
        or len(identity_audit["sha256"]) != 64
    ):
        raise ValueError("source inventory identity repair audit identity is invalid")
    identity_audit_path = path.parent.parent / identity_audit["path"]
    if (
        not identity_audit_path.is_file()
        or identity_audit_path.stat().st_size != identity_audit["bytes"]
        or _sha256(identity_audit_path) != identity_audit["sha256"]
    ):
        raise ValueError("source inventory identity repair audit artifact drifted")
    pre_identity = identity_audit["original_continuity_audit"]
    pre_identity_path = path.parent.parent / pre_identity["path"]
    if (
        pre_identity.get("schema") != "task37-full-pot-plant-identity-audit/2"
        or pre_identity.get("sample_count") != TARGET_SAMPLE_COUNT
        or pre_identity.get("endpoint_count") != TARGET_SAMPLE_COUNT * 2
        or not isinstance(pre_identity.get("fail_count"), int)
        or pre_identity["fail_count"] <= 0
        or not pre_identity_path.is_file()
        or pre_identity_path.stat().st_size != pre_identity.get("bytes")
        or _sha256(pre_identity_path) != pre_identity.get("sha256")
    ):
        raise ValueError("pre-repair identity audit artifact drifted")

    continuity_audit = value.get("continuity_audit")
    if continuity_audit != {
        "schema": "task37-selected-pot-slot-continuity-audit/2",
        "path": "config/pot_slot_continuity_audit.json",
        "bytes": continuity_audit.get("bytes") if isinstance(continuity_audit, dict) else None,
        "sha256": continuity_audit.get("sha256") if isinstance(continuity_audit, dict) else None,
        "sample_count": TARGET_SAMPLE_COUNT,
        "endpoint_count": TARGET_SAMPLE_COUNT * 2,
        "pass_count": TARGET_SAMPLE_COUNT,
    }:
        raise ValueError("source inventory selected continuity audit record is invalid")
    if not isinstance(continuity_audit["bytes"], int) or continuity_audit["bytes"] <= 0:
        raise ValueError("selected continuity audit byte size is invalid")
    if not isinstance(continuity_audit["sha256"], str) or len(continuity_audit["sha256"]) != 64:
        raise ValueError("selected continuity audit SHA-256 is invalid")
    continuity_audit_path = path.parent.parent / continuity_audit["path"]
    if not continuity_audit_path.is_file():
        raise ValueError("selected continuity audit artifact is missing")
    if continuity_audit_path.stat().st_size != continuity_audit["bytes"]:
        raise ValueError("selected continuity audit byte size drifted")
    if _sha256(continuity_audit_path) != continuity_audit["sha256"]:
        raise ValueError("selected continuity audit SHA-256 drifted")
    continuity_audit_payload = json.loads(
        continuity_audit_path.read_text(encoding="utf-8")
    )
    if (
        continuity_audit_payload.get("schema") != continuity_audit["schema"]
        or continuity_audit_payload.get("status") != "PASS"
        or continuity_audit_payload.get("sample_count") != TARGET_SAMPLE_COUNT
        or continuity_audit_payload.get("endpoint_count") != TARGET_SAMPLE_COUNT * 2
        or continuity_audit_payload.get("metric_endpoint_count")
        != TARGET_SAMPLE_COUNT * 4
        or continuity_audit_payload.get("pass_count") != TARGET_SAMPLE_COUNT
        or continuity_audit_payload.get("fail_count") != 0
        or continuity_audit_payload.get("worker_failure_count") != 0
    ):
        raise ValueError("selected continuity audit payload summary drifted")
    stage_aware_repair_plan = value.get("stage_aware_repair_plan")
    if (
        not isinstance(stage_aware_repair_plan, dict)
        or stage_aware_repair_plan.get("schema")
        != "task37-stage-aware-visible-input-repair-plan/1"
        or stage_aware_repair_plan.get("path")
        != "config/stage_aware_visible_input_repair_plan.json"
        or not isinstance(stage_aware_repair_plan.get("bytes"), int)
        or stage_aware_repair_plan["bytes"] <= 0
        or not isinstance(stage_aware_repair_plan.get("sha256"), str)
        or len(stage_aware_repair_plan["sha256"]) != 64
    ):
        raise ValueError("stage-aware visible-Input repair plan record is invalid")
    stage_aware_repair_path = path.parent.parent / stage_aware_repair_plan["path"]
    if (
        not stage_aware_repair_path.is_file()
        or stage_aware_repair_path.stat().st_size
        != stage_aware_repair_plan["bytes"]
        or _sha256(stage_aware_repair_path) != stage_aware_repair_plan["sha256"]
    ):
        raise ValueError("stage-aware visible-Input repair plan drifted")
    stage_aware_repair_payload = json.loads(
        stage_aware_repair_path.read_text(encoding="utf-8")
    )
    if (
        stage_aware_repair_payload.get("schema")
        != stage_aware_repair_plan["schema"]
        or stage_aware_repair_payload.get("status")
        != "FULL_ENDPOINT_REAUDIT_PASS"
        or stage_aware_repair_payload.get("post_repair_sample_count")
        != TARGET_SAMPLE_COUNT
        or stage_aware_repair_payload.get("raw_frame_count")
        != TARGET_SAMPLE_COUNT * NUM_FRAMES * 2
        or not isinstance(
            stage_aware_repair_payload.get("visible_plant_lane_count"), int
        )
        or not isinstance(
            stage_aware_repair_payload.get(
                "pre_emergence_to_germination_lane_count"
            ),
            int,
        )
        or stage_aware_repair_payload["visible_plant_lane_count"]
        + stage_aware_repair_payload["pre_emergence_to_germination_lane_count"]
        != TARGET_SAMPLE_COUNT
        or stage_aware_repair_payload.get("endpoint_count")
        != TARGET_SAMPLE_COUNT * 4
        or not isinstance(
            stage_aware_repair_payload.get("manual_stage_review_count"), int
        )
        or stage_aware_repair_payload["manual_stage_review_count"] < 0
        or not isinstance(
            stage_aware_repair_payload.get("lowest_visible_review_count"), int
        )
        or not 0
        <= stage_aware_repair_payload["lowest_visible_review_count"]
        <= TARGET_SAMPLE_COUNT
        or not isinstance(
            stage_aware_repair_payload.get("carry_forward_source_count"), int
        )
        or not isinstance(
            stage_aware_repair_payload.get("fresh_source_count"), int
        )
        or stage_aware_repair_payload["carry_forward_source_count"]
        + stage_aware_repair_payload["fresh_source_count"]
        != TARGET_SAMPLE_COUNT
    ):
        raise ValueError("stage-aware visible-Input repair plan is incomplete")

    visible_input_audit = value.get("visible_input_audit")
    if not isinstance(visible_input_audit, dict):
        raise ValueError("visible-Input audit record is missing")
    if (
        visible_input_audit.get("schema")
        != "task37-stage-aware-visible-input-audit/2"
        or visible_input_audit.get("path")
        != "config/visible_input_repair_audit.json"
        or visible_input_audit.get("sample_count") != TARGET_SAMPLE_COUNT
        or visible_input_audit.get("endpoint_count") != TARGET_SAMPLE_COUNT * 4
        or visible_input_audit.get("pass_count") != TARGET_SAMPLE_COUNT
        or visible_input_audit.get("fail_count") != 0
        or not isinstance(visible_input_audit.get("germpred_count"), int)
        or visible_input_audit["germpred_count"] < 0
        or not isinstance(visible_input_audit.get("visible_plant_count"), int)
        or not isinstance(
            visible_input_audit.get("pre_emergence_to_germination_count"), int
        )
        or visible_input_audit["visible_plant_count"]
        + visible_input_audit["pre_emergence_to_germination_count"]
        != TARGET_SAMPLE_COUNT
        or visible_input_audit.get("manual_stage_review_count")
        != stage_aware_repair_payload["manual_stage_review_count"]
        or visible_input_audit.get("lowest_visible_review_count")
        != stage_aware_repair_payload["lowest_visible_review_count"]
        or visible_input_audit.get("carry_forward_source_count")
        != stage_aware_repair_payload["carry_forward_source_count"]
        or visible_input_audit.get("fresh_source_count")
        != stage_aware_repair_payload["fresh_source_count"]
        or not isinstance(visible_input_audit.get("bytes"), int)
        or visible_input_audit["bytes"] <= 0
        or not isinstance(visible_input_audit.get("sha256"), str)
        or len(visible_input_audit["sha256"]) != 64
    ):
        raise ValueError("visible-Input audit record is invalid")
    visible_input_path = path.parent.parent / visible_input_audit["path"]
    if (
        not visible_input_path.is_file()
        or visible_input_path.stat().st_size != visible_input_audit["bytes"]
        or _sha256(visible_input_path) != visible_input_audit["sha256"]
    ):
        raise ValueError("visible-Input audit artifact drifted")
    visible_input_payload = json.loads(visible_input_path.read_text(encoding="utf-8"))
    if (
        visible_input_payload.get("schema") != visible_input_audit["schema"]
        or visible_input_payload.get("status") != "PASS"
        or visible_input_payload.get("sample_count") != TARGET_SAMPLE_COUNT
        or visible_input_payload.get("endpoint_count") != TARGET_SAMPLE_COUNT * 4
        or visible_input_payload.get("pass_count") != TARGET_SAMPLE_COUNT
        or visible_input_payload.get("fail_count") != 0
        or visible_input_payload.get("germpred_count")
        != visible_input_audit["germpred_count"]
        or visible_input_payload.get("visible_plant_count")
        != visible_input_audit["visible_plant_count"]
        or visible_input_payload.get("pre_emergence_to_germination_count")
        != visible_input_audit["pre_emergence_to_germination_count"]
        or visible_input_payload.get("manual_stage_review_count")
        != visible_input_audit["manual_stage_review_count"]
        or visible_input_payload.get("lowest_visible_review_count")
        != visible_input_audit["lowest_visible_review_count"]
        or visible_input_payload.get("carry_forward_source_count")
        != visible_input_audit["carry_forward_source_count"]
        or visible_input_payload.get("fresh_source_count")
        != visible_input_audit["fresh_source_count"]
    ):
        raise ValueError("visible-Input audit payload summary drifted")
    _validate_object_record(value.get("source_catalog"), field="source catalog")
    _validate_object_record(value.get("dataset_card"), field="dataset card")

    releases = value.get("source_releases")
    if not isinstance(releases, list) or not releases:
        raise ValueError("source releases are missing")
    release_ids: set[str] = set()
    for release in releases:
        if not isinstance(release, dict):
            raise ValueError("source release must be an object")
        release_id = release.get("release_id")
        if not isinstance(release_id, str) or not release_id or release_id in release_ids:
            raise ValueError("release_id values must be non-empty and unique")
        release_ids.add(release_id)
        for key in ("dataset", "official_url", "license"):
            if not isinstance(release.get(key), str) or not release[key]:
                raise ValueError(f"source release {key} is missing")
        _validate_object_record(release.get("archive"), field="source archive")

    sources = value.get("sources")
    if not isinstance(sources, list) or len(sources) != TARGET_SAMPLE_COUNT:
        raise ValueError("source inventory count is not exactly 1,000")
    if [source.get("index") for source in sources] != list(range(TARGET_SAMPLE_COUNT)):
        raise ValueError("source inventory indices are not zero-based and contiguous")
    if [_source_sort_key(source) for source in sources] != sorted(
        _source_sort_key(source) for source in sources
    ):
        raise ValueError("source inventory differs from frozen source/sequence/time order")
    source_records_hash = _json_sha256(sources)
    if (
        stage_aware_repair_payload.get("source_records_sha256")
        != source_records_hash
        or visible_input_payload.get("source_records_sha256")
        != source_records_hash
    ):
        raise ValueError("stage-aware audit source records drifted")

    source_ids: set[str] = set()
    raw_keys: set[tuple[str, str]] = set()
    raw_hashes: set[str] = set()
    decoded_hashes: set[str] = set()
    source_video_ordinals: set[tuple[str, int]] = set()
    sequence_splits: dict[tuple[str, str], str] = {}
    for source in sources:
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in source_ids:
            raise ValueError("source_id values must be non-empty and unique")
        source_ids.add(source_id)
        release_id = source.get("release_id")
        if release_id not in release_ids:
            raise ValueError("source refers to an unknown release")
        for key in (
            "dataset",
            "crop",
            "sequence_id",
            "camera_region",
            "raw_camera_region",
            "input_phase",
            "semantic_profile",
            "input_visibility_lane",
            "target_stage",
            "stage_review_method",
        ):
            if not isinstance(source.get(key), str) or not source[key]:
                raise ValueError(f"source {key} is missing")
        if source["crop"] not in ALLOWED_PROMPT_CROPS:
            raise ValueError("source crop is not an allowed human-readable Prompt crop")
        if source["input_visibility_lane"] not in {
            "visible_plant",
            "pre_emergence_to_germination",
        }:
            raise ValueError("source input_visibility_lane is unsupported")
        if source["target_stage"] not in {"visibly_grown", "germination_only"}:
            raise ValueError("source target_stage is unsupported")
        if (
            source["input_visibility_lane"] == "pre_emergence_to_germination"
            and source["target_stage"] != "germination_only"
        ):
            raise ValueError("pre-emergence Input requires a germination-only Target")
        if (
            source["input_visibility_lane"] == "pre_emergence_to_germination"
            and source["input_phase"] != "planted seeds before visible emergence"
        ):
            raise ValueError("pre-emergence Input phase is inconsistent")
        if (
            source["input_visibility_lane"] == "visible_plant"
            and source["input_phase"] != "visible germination or early seedling growth"
        ):
            raise ValueError("visible-plant Input phase is inconsistent")
        if not isinstance(source.get("source_priority"), int) or source["source_priority"] < 0:
            raise ValueError("source_priority is invalid")
        if not isinstance(source.get("source_block_index"), int) or source["source_block_index"] < 0:
            raise ValueError("source_block_index is invalid")
        crop_box = source.get("crop_box")
        if (
            not isinstance(crop_box, list)
            or len(crop_box) != 4
            or not all(isinstance(item, int) for item in crop_box)
            or not (0 <= crop_box[0] < crop_box[2] <= WIDTH)
            or not (0 <= crop_box[1] < crop_box[3] <= HEIGHT)
        ):
            raise ValueError("source crop_box is invalid")
        if source["semantic_profile"] not in {
            "annotation-germination-growth-v1",
            "excess-green-growth-v2",
            "side-view-germination-visual-change-v1",
        }:
            raise ValueError("source semantic profile is unsupported")
        split = source.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError("source split must be train, val, or test")
        sequence_key = (release_id, source["sequence_id"])
        prior_split = sequence_splits.setdefault(sequence_key, split)
        if prior_split != split:
            raise ValueError("one fixed-camera sequence crosses dataset splits")

        regime = source.get("regime")
        if not isinstance(regime, dict) or regime.get("type") not in ALLOWED_REGIME_TYPES:
            raise ValueError("source-recorded regime is missing or unsupported")
        if not isinstance(regime.get("prompt_summary"), str) or not regime["prompt_summary"].strip():
            raise ValueError("source-recorded condition summary is missing")
        if "\n" in regime["prompt_summary"]:
            raise ValueError("source-recorded condition summary must be one line")
        if regime["prompt_summary"] not in ALLOWED_RECORDED_CONDITIONS:
            raise ValueError("source-recorded condition is not an allowed provenance value")
        _validate_object_record(regime.get("record"), field="regime record")
        if not isinstance(regime["record"].get("locator"), str) or not regime["record"]["locator"]:
            raise ValueError("regime record locator is missing")

        if release_id.startswith("commons-"):
            source_video = source.get("source_video")
            _validate_object_record(source_video, field="continuous source video")
            if (
                not isinstance(source_video.get("decoded_frame_count"), int)
                or source_video["decoded_frame_count"] < NUM_FRAMES * 2
                or not isinstance(source_video.get("capture_clock"), dict)
            ):
                raise ValueError("continuous source-video evidence is incomplete")
        elif "source_video" in source:
            raise ValueError("still-image source unexpectedly carries source-video evidence")
        if release_id == "mendeley-germpred-v2":
            _validate_germpred_capacity_evidence(source.get("capacity_evidence"))

        input_frames = source.get("input_frames")
        target_frames = source.get("target_frames")
        if not isinstance(input_frames, list) or len(input_frames) != NUM_FRAMES:
            raise ValueError("Input must contain exactly 24 source frames")
        if not isinstance(target_frames, list) or len(target_frames) != NUM_FRAMES:
            raise ValueError("Target must contain exactly 24 source frames")
        input_positions = [
            _validate_frame_record(
                frame,
                role="input",
                release_id=release_id,
                sequence_id=source["sequence_id"],
                raw_camera_region=source["raw_camera_region"],
            )
            for frame in input_frames
        ]
        target_positions = [
            _validate_frame_record(
                frame,
                role="target",
                release_id=release_id,
                sequence_id=source["sequence_id"],
                raw_camera_region=source["raw_camera_region"],
            )
            for frame in target_frames
        ]
        if input_positions != sorted(input_positions) or len(set(input_positions)) != NUM_FRAMES:
            raise ValueError("Input capture positions must be chronological and unique")
        if target_positions != sorted(target_positions) or len(set(target_positions)) != NUM_FRAMES:
            raise ValueError("Target capture positions must be chronological and unique")
        if input_positions[-1] >= target_positions[0]:
            raise ValueError("Target is not later than Input in the source chronology")
        if (input_positions[-1][0] - input_positions[0][0]).total_seconds() < MIN_SIDE_SPAN_SECONDS:
            raise ValueError("Input time span is below the frozen minimum")
        if (target_positions[-1][0] - target_positions[0][0]).total_seconds() < MIN_SIDE_SPAN_SECONDS:
            raise ValueError("Target time span is below the frozen minimum")
        if (target_positions[-1][0] - input_positions[0][0]).total_seconds() < MIN_FULL_SPAN_SECONDS:
            raise ValueError("sample time span is below the frozen minimum")
        boundary_gap_seconds = (target_positions[0][0] - input_positions[-1][0]).total_seconds()
        prediction_horizon_seconds = (
            target_positions[-1][0] - input_positions[-1][0]
        ).total_seconds()
        prompt_days = source.get("prompt_days")
        minimum_prompt_days = (
            MIN_GERMPRED_PROMPT_DAYS
            if release_id == "mendeley-germpred-v2"
            else MIN_PROMPT_DAYS
        )
        if not isinstance(prompt_days, int) or prompt_days < minimum_prompt_days:
            raise ValueError("source prompt_days is below the profile-specific minimum")
        if prompt_days != round(prediction_horizon_seconds / 86400):
            raise ValueError(
                "source prompt_days differs from the recorded Input-end-to-Target-end "
                "prediction horizon"
            )
        if not isinstance(source.get("boundary_gap_seconds"), (int, float)) or not math.isclose(
            source["boundary_gap_seconds"], boundary_gap_seconds, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(
                "source boundary_gap_seconds differs from the recorded Input-end-to-Target-start "
                "boundary gap"
            )
        if not isinstance(source.get("prediction_horizon_seconds"), (int, float)) or not math.isclose(
            source["prediction_horizon_seconds"],
            prediction_horizon_seconds,
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "source prediction_horizon_seconds differs from the recorded "
                "Input-end-to-Target-end prediction horizon"
            )
        if not isinstance(source.get("source_block_count"), int) or source["source_block_count"] < 2:
            raise ValueError("source_block_count must be at least two")
        reserved = source.get("reserved_middle_frame_count")
        if reserved is not None and (not isinstance(reserved, int) or reserved < 0):
            raise ValueError("reserved_middle_frame_count must be null or non-negative")
        construction_method = source.get("construction_method")
        if construction_method not in {
            "stage-separated-middle-reserve-v1",
            "continuity-repair-unused-pool-v1",
            "commons-disjoint-decoded-frame-pair-v1",
            "global-chronological-half-block-matching-v2",
            "global-rendered-crop-half-block-matching-v7",
            "horti-recorded-stage-pair-v1",
            "inrae-visible-tray-region-matching-v1",
            "mendeley-germpred-annotated-sequence-v1",
            "mendeley-germpred-visible-sprout-window-v2",
            "commons-distinct-real-photo-observation-pair-v1",
            "commons-visible-sprout-real-photo-pair-v2",
        }:
            raise ValueError("source construction_method is missing or unsupported")
        _validate_sample_quality(source.get("quality"))
        _validate_semantic_quality(
            source.get("semantic_quality"),
            profile=source["semantic_profile"],
            sample_quality=source["quality"],
            horti=release_id.startswith("horti-"),
        )
        _validate_continuity_quality(source.get("continuity_quality"))
        if source["continuity_quality"]["profile"] != profile_for_release(release_id):
            raise ValueError("source continuity profile differs from its release geometry")

        for frame in input_frames + target_frames:
            raw_identity = (release_id, frame["archive_member"])
            if raw_identity in raw_keys:
                raise ValueError("archive member reused across canonical samples")
            if frame["sha256"] in raw_hashes:
                raise ValueError("byte-identical Raw frame reused across canonical samples")
            decoded_hash = frame["quality"]["decoded_pixel_sha256"]
            if decoded_hash in decoded_hashes:
                raise ValueError("decoded-identical frame reused across canonical samples")
            raw_keys.add(raw_identity)
            raw_hashes.add(frame["sha256"])
            decoded_hashes.add(decoded_hash)
            if frame.get("quality_method") == "pillow-box-gray-v1":
                ordinal_identity = (release_id, frame["source_frame_index"])
                if ordinal_identity in source_video_ordinals:
                    raise ValueError("source-video frame ordinal reused across canonical samples")
                source_video_ordinals.add(ordinal_identity)
    visible_source_count = sum(
        source["input_visibility_lane"] == "visible_plant" for source in sources
    )
    pre_emergence_source_count = TARGET_SAMPLE_COUNT - visible_source_count
    if (
        stage_aware_repair_payload["visible_plant_lane_count"]
        != visible_source_count
        or stage_aware_repair_payload[
            "pre_emergence_to_germination_lane_count"
        ]
        != pre_emergence_source_count
        or visible_input_audit["visible_plant_count"] != visible_source_count
        or visible_input_audit["pre_emergence_to_germination_count"]
        != pre_emergence_source_count
    ):
        raise ValueError("stage-aware source lane counts drifted")
    audit_samples = continuity_audit_payload.get("samples")
    if not isinstance(audit_samples, list) or len(audit_samples) != TARGET_SAMPLE_COUNT:
        raise ValueError("selected continuity audit sample rows are incomplete")
    for source, audit_sample in zip(sources, audit_samples, strict=True):
        if (
            audit_sample.get("index") != source["index"]
            or audit_sample.get("source_id") != source["source_id"]
            or audit_sample.get("quality") != source["quality"]
            or audit_sample.get("semantic_quality") != source["semantic_quality"]
            or audit_sample.get("continuity_quality") != source["continuity_quality"]
        ):
            raise ValueError("selected continuity audit sample identity drifted")
        expected_metric_endpoints = []
        for role, frame in (
            ("input_first", source["input_frames"][0]),
            ("input_last", source["input_frames"][-1]),
            ("target_first", source["target_frames"][0]),
            ("target_last", source["target_frames"][-1]),
        ):
            expected_metric_endpoints.append(
                {
                    "role": role,
                    **{
                        key: frame[key]
                        for key in ("relative_key", "version_id", "bytes", "sha256")
                    },
                }
            )
        if audit_sample.get("metric_endpoints") != expected_metric_endpoints:
            raise ValueError("selected continuity audit metric endpoint identity drifted")
        for role in ("input", "target"):
            frame = source[f"{role}_frames"][-1]
            if audit_sample.get(f"{role}_endpoint") != {
                key: frame[key] for key in ("relative_key", "version_id", "bytes", "sha256")
            }:
                raise ValueError("selected continuity audit endpoint identity drifted")
    visible_samples = visible_input_payload.get("samples")
    if not isinstance(visible_samples, list) or len(visible_samples) != TARGET_SAMPLE_COUNT:
        raise ValueError("visible-Input audit sample rows are incomplete")
    if visible_input_audit["germpred_count"] != sum(
        source["release_id"] == "mendeley-germpred-v2" for source in sources
    ):
        raise ValueError("visible-Input audit GermPred count drifted")
    carried_visible_sources = 0
    fresh_visible_sources = 0
    for source, visible_sample in zip(sources, visible_samples, strict=True):
        input_first = source["input_frames"][0]
        expected_visible_endpoints = []
        for role, frame in (
            ("input_first", source["input_frames"][0]),
            ("input_last", source["input_frames"][-1]),
            ("target_first", source["target_frames"][0]),
            ("target_last", source["target_frames"][-1]),
        ):
            expected_visible_endpoints.append(
                {
                    "role": role,
                    **{
                        key: frame[key]
                        for key in ("relative_key", "version_id", "bytes", "sha256")
                    },
                }
            )
        visible_metric_endpoints = visible_sample.get("metric_endpoints")
        if (
            not isinstance(visible_metric_endpoints, list)
            or len(visible_metric_endpoints) != 4
            or [
                {
                    key: endpoint[key]
                    for key in (
                        "role",
                        "relative_key",
                        "version_id",
                        "bytes",
                        "sha256",
                    )
                }
                for endpoint in visible_metric_endpoints
            ]
            != expected_visible_endpoints
        ):
            raise ValueError("visible-Input exact endpoint evidence drifted")
        acquisition_modes = {
            endpoint.get("acquisition") for endpoint in visible_metric_endpoints
        }
        if acquisition_modes == {"trusted_content_equivalent_carry_forward"}:
            carried_visible_sources += 1
        elif "trusted_content_equivalent_carry_forward" not in acquisition_modes:
            fresh_visible_sources += 1
        else:
            raise ValueError("partial endpoint carry-forward is forbidden")
        if (
            visible_sample.get("index") != source["index"]
            or visible_sample.get("source_id") != source["source_id"]
            or visible_sample.get("status") != "PASS"
            or visible_sample.get("input_visibility_lane")
            != source["input_visibility_lane"]
            or visible_sample.get("target_stage") != source["target_stage"]
            or not isinstance(visible_sample.get("method"), str)
            or not visible_sample["method"]
            or visible_sample.get("input_first")
            != {
                key: input_first[key]
                for key in ("relative_key", "version_id", "bytes", "sha256")
            }
        ):
            raise ValueError("visible-Input audit sample identity drifted")
        if source["input_visibility_lane"] == "pre_emergence_to_germination":
            if (
                visible_sample.get("target_stage") != "germination_only"
                or visible_sample.get("method")
                != "full-contact-sheet-target-stage-review"
                or visible_sample.get("review_decision")
                != "MANUAL_TARGET_GERMINATION_ONLY_CONFIRMED"
                or visible_sample.get("included_in_stage_review") is not True
            ):
                raise ValueError("pre-emergence exception evidence drifted")
        elif visible_sample.get("review_decision") not in {
            "AUTOMATED_VISIBLE_INPUT_CONFIRMED",
            "MANUAL_VISIBLE_SPROUT_CONFIRMED",
            "ANNOTATION_VISIBLE_GERMINATION_CONFIRMED",
        }:
            raise ValueError("visible-Input confirmation evidence is missing")
        if source["release_id"] == "mendeley-germpred-v2":
            evidence = source["capacity_evidence"]
            if (
                visible_sample.get("method") != "germpred-pg-el-annotation"
                or visible_sample.get("input_first_germinated_count")
                != evidence["germinated_counts"]["input_first"]
                or visible_sample.get("input_first_ordinal")
                != evidence["selected_window"]["input_first_ordinal"]
            ):
                raise ValueError("GermPred visible-Input annotation evidence drifted")
    if (
        sum(
            sample.get("included_in_stage_review") is True
            for sample in visible_samples
        )
        != visible_input_audit["manual_stage_review_count"]
        or sum(
            sample.get("included_in_lowest_visible_review") is True
            for sample in visible_samples
        )
        != visible_input_audit["lowest_visible_review_count"]
        or carried_visible_sources
        != visible_input_audit["carry_forward_source_count"]
        or fresh_visible_sources != visible_input_audit["fresh_source_count"]
    ):
        raise ValueError("visible-Input review or carry-forward counts drifted")
    zero_exception_record = value.get("visible_input_zero_exception_filter")
    if not isinstance(zero_exception_record, dict):
        raise ValueError("zero-exception visible-Input filter record is missing")
    zero_exception_path = path.parent.parent / zero_exception_record.get("path", "")
    if (
        zero_exception_record.get("schema_version")
        != "task37-zero-exception-visible-input-filter/1.0.0"
        or zero_exception_record.get("excluded_count")
            != TARGET_SAMPLE_COUNT - ZERO_EXCEPTION_BASE_SAMPLE_COUNT
        or zero_exception_record.get("effective_base_count")
        != ZERO_EXCEPTION_BASE_SAMPLE_COUNT
        or not zero_exception_path.is_file()
        or zero_exception_path.stat().st_size != zero_exception_record.get("bytes")
        or _sha256(zero_exception_path) != zero_exception_record.get("sha256")
    ):
        raise ValueError("zero-exception visible-Input filter artifact drifted")
    zero_exception = json.loads(zero_exception_path.read_text(encoding="utf-8"))
    excluded_sources = [
        source
        for source in sources
        if source.get("input_visibility_lane") == "pre_emergence_to_germination"
    ]
    expected_exclusions = [
        {
            "historical_index": source["index"],
            "source_id": source["source_id"],
            "release_id": source["release_id"],
            "sequence_id": source["sequence_id"],
            "input_visibility_lane": source["input_visibility_lane"],
            "target_stage": source["target_stage"],
            "reason": "Input contains no human-visible sprout, root, crown, or seedling",
        }
        for source in excluded_sources
    ]
    if (
        zero_exception.get("schema_version") != zero_exception_record["schema_version"]
        or zero_exception.get("status") != "PASS"
        or zero_exception.get("historical_base_count") != TARGET_SAMPLE_COUNT
        or zero_exception.get("excluded_count") != len(expected_exclusions)
        or zero_exception.get("effective_base_count") != ZERO_EXCEPTION_BASE_SAMPLE_COUNT
        or zero_exception.get("excluded") != expected_exclusions
    ):
        raise ValueError("zero-exception visible-Input exclusions are incomplete")
    visible_historical_sources = [
        source
        for source in sources
        if source.get("input_visibility_lane") == "visible_plant"
    ]
    if (
        len(visible_historical_sources) != ZERO_EXCEPTION_BASE_SAMPLE_COUNT
        or any(source["target_stage"] != "visibly_grown" for source in visible_historical_sources)
    ):
        raise ValueError("effective base contains a non-visible Input")
    metric_exclusion_record = value.get("generation_metric_v86_exclusions")
    if not isinstance(metric_exclusion_record, dict):
        raise ValueError("v8.6 generation-metric exclusion record is missing")
    metric_exclusion_path = path.parent.parent / metric_exclusion_record.get("path", "")
    if (
        metric_exclusion_record.get("schema_version")
        != "task37-generation-metric-v86-exclusions/1.0.0"
        or metric_exclusion_record.get("excluded_count")
        != ZERO_EXCEPTION_BASE_SAMPLE_COUNT - VISIBLE_BASE_SAMPLE_COUNT
        or metric_exclusion_record.get("effective_visible_base_count")
        != VISIBLE_BASE_SAMPLE_COUNT
        or not metric_exclusion_path.is_file()
        or metric_exclusion_path.stat().st_size != metric_exclusion_record.get("bytes")
        or _sha256(metric_exclusion_path) != metric_exclusion_record.get("sha256")
    ):
        raise ValueError("v8.6 generation-metric exclusion artifact drifted")
    metric_exclusions = json.loads(metric_exclusion_path.read_text(encoding="utf-8"))
    excluded_metric_ids = {
        row.get("source_id") for row in metric_exclusions.get("excluded", [])
    }
    if (
        metric_exclusions.get("schema_version") != metric_exclusion_record["schema_version"]
        or metric_exclusions.get("status") != "PASS"
        or metric_exclusions.get("historical_visible_base_count")
        != ZERO_EXCEPTION_BASE_SAMPLE_COUNT
        or metric_exclusions.get("excluded_count") != len(excluded_metric_ids)
        or metric_exclusions.get("effective_visible_base_count") != VISIBLE_BASE_SAMPLE_COUNT
        or not excluded_metric_ids.issubset(
            {source["source_id"] for source in visible_historical_sources}
        )
    ):
        raise ValueError("v8.6 generation-metric exclusions are incomplete")
    visible_sources = [
        {**source, "index": index}
        for index, source in enumerate(
            source
            for source in visible_historical_sources
            if source["source_id"] not in excluded_metric_ids
        )
    ]
    if len(visible_sources) != VISIBLE_BASE_SAMPLE_COUNT:
        raise ValueError("v8.6 effective visible base count differs")
    augmentation_record = value.get("chronomagic_augmentation")
    if not isinstance(augmentation_record, dict):
        raise ValueError("ChronoMagic augmentation record is missing")
    augmentation_path = path.parent.parent / augmentation_record.get("path", "")
    if (
        augmentation_record.get("schema_version")
        != "task37-chronomagic-augmentation/1.1.0"
        or augmentation_record.get("sample_count") != CHRONOMAGIC_AUDITED_SAMPLE_COUNT
        or augmentation_record.get("effective_sample_count") != CHRONOMAGIC_SAMPLE_COUNT
        or augmentation_record.get("exclusion_reason")
        != "source family removed after Owner review found retained near-static Input/Target pairs"
        or not augmentation_path.is_file()
        or augmentation_path.stat().st_size != augmentation_record.get("bytes")
        or _sha256(augmentation_path) != augmentation_record.get("sha256")
    ):
        raise ValueError("ChronoMagic augmentation artifact drifted")
    augmentation = json.loads(augmentation_path.read_text(encoding="utf-8"))
    if (
        augmentation.get("schema_version") != augmentation_record["schema_version"]
        or augmentation.get("status") != "PASS"
        or augmentation.get("sample_count") != augmentation_record["sample_count"]
        or augmentation.get("frame_count") != augmentation_record["sample_count"] * 48
    ):
        raise ValueError("ChronoMagic augmentation summary is invalid")
    extra_sources = augmentation.get("sources")
    if (
        not isinstance(extra_sources, list)
        or len(extra_sources) != CHRONOMAGIC_AUDITED_SAMPLE_COUNT
        or [source.get("index") for source in extra_sources]
        != list(range(TARGET_SAMPLE_COUNT, TARGET_SAMPLE_COUNT + CHRONOMAGIC_AUDITED_SAMPLE_COUNT))
    ):
        raise ValueError("ChronoMagic augmentation indices are incomplete")
    extra_ids: set[str] = set()
    extra_raw_hashes: set[str] = set()
    extra_ordinals: set[tuple[str, int]] = set()
    for source in extra_sources:
        if (
            source.get("release_id") != "commons-chronomagic-cc-by-4-v1"
            or source.get("semantic_profile") != "continuous-visible-growth-v1"
            or source.get("construction_method") != "chronomagic-consecutive-decoded-frames-v1"
            or source.get("input_visibility_lane") != "visible_plant"
            or source.get("target_stage") != "visibly_grown"
        ):
            raise ValueError("ChronoMagic augmentation semantics drifted")
        if source.get("source_id") in source_ids or source.get("source_id") in extra_ids:
            raise ValueError("ChronoMagic source identity is reused")
        extra_ids.add(source["source_id"])
        frames = source.get("input_frames", []) + source.get("target_frames", [])
        if len(frames) != 48:
            raise ValueError("ChronoMagic source does not contain exact 24+24 frames")
        ordinals = [frame.get("source_frame_index") for frame in frames]
        if ordinals != list(range(ordinals[0], ordinals[0] + 48)):
            raise ValueError("ChronoMagic source frames are not consecutive")
        _validate_sample_quality(source.get("quality"))
        _validate_semantic_quality(
            source.get("semantic_quality"),
            profile=source["semantic_profile"],
            sample_quality=source["quality"],
        )
        _validate_continuity_quality(source.get("continuity_quality"))
        for frame in frames:
            _validate_frame_record(
                frame,
                role="ChronoMagic",
                release_id=source["release_id"],
                sequence_id=source["sequence_id"],
                raw_camera_region=source["raw_camera_region"],
            )
            if frame["sha256"] in raw_hashes or frame["sha256"] in extra_raw_hashes:
                raise ValueError("ChronoMagic materialized Raw frame is reused")
            extra_raw_hashes.add(frame["sha256"])
            identity = (source["sequence_id"], frame["source_frame_index"])
            if identity in extra_ordinals:
                raise ValueError("ChronoMagic source-video ordinal is reused")
            extra_ordinals.add(identity)
    if CHRONOMAGIC_AUDITED_SAMPLE_COUNT:
        visible_growth_record = augmentation.get("audit_records", {}).get("visible_growth")
        if not isinstance(visible_growth_record, dict):
            raise ValueError("ChronoMagic visible-growth audit record is missing")
        visible_growth_path = path.parent.parent / visible_growth_record.get("path", "")
        if (
            not visible_growth_path.is_file()
            or _sha256(visible_growth_path) != visible_growth_record.get("sha256")
        ):
            raise ValueError("ChronoMagic visible-growth audit artifact drifted")
        visible_growth = json.loads(visible_growth_path.read_text(encoding="utf-8"))
        visible_rows = visible_growth.get("rows")
        if (
            visible_growth.get("schema_version")
            != "task37-chronomagic-visible-growth-audit/1.0.0"
            or visible_growth.get("audited_count") != 181
            or visible_growth.get("pass_count") != CHRONOMAGIC_AUDITED_SAMPLE_COUNT
            or visible_growth.get("fail_count") != 181 - CHRONOMAGIC_AUDITED_SAMPLE_COUNT
            or not isinstance(visible_rows, list)
            or len(visible_rows) != 181
            or {row.get("source_id") for row in visible_rows if row.get("decision") == "PASS"}
            != extra_ids
        ):
            raise ValueError("ChronoMagic visible-growth audit coverage is incomplete")
    reindexed_extra_sources = []
    combined = dict(value)
    combined["sources"] = visible_sources + reindexed_extra_sources
    combined["source_releases"] = releases
    effective_release_counts: dict[str, int] = {}
    for source in visible_sources + reindexed_extra_sources:
        release_id = source["release_id"]
        effective_release_counts[release_id] = effective_release_counts.get(release_id, 0) + 1
    combined["release_counts"] = effective_release_counts
    combined["expected_count"] = FINAL_SAMPLE_COUNT
    combined["target_count"] = FINAL_SAMPLE_COUNT
    combined["selected_raw_frame_count"] = FINAL_SAMPLE_COUNT * 48
    return combined


def _validate_raw_frame(item: dict[str, Any], raw_root: Path) -> Path:
    path = raw_root / item["relative_key"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"Raw byte size mismatch: {item['relative_key']}")
    if _sha256(path) != item["sha256"]:
        raise ValueError(f"Raw SHA-256 mismatch: {item['relative_key']}")
    probe = _probe_image(path)
    if probe["codec_name"] not in {"mjpeg", "png"}:
        raise ValueError(f"Raw source is not JPEG/PNG: {item['relative_key']}")
    if (probe["width"], probe["height"]) != (item["width"], item["height"]):
        raise ValueError(f"Raw dimensions mismatch: {item['relative_key']}")
    _full_decode(path)
    pixels = (
        _gray_pixels_pillow(path)
        if item.get("quality_method")
        in {"pillow-box-gray-v1", "pillow-box-gray-still-v1"}
        else _gray_pixels(path)
    )
    measured = _pixel_quality(pixels)
    if measured != item["quality"]:
        raise ValueError(f"Raw decoded quality/hash mismatch: {item['relative_key']}")
    return path


def _continuous_video_continuity(source: dict[str, Any]) -> dict[str, Any]:
    frames = source["input_frames"] + source["target_frames"]
    ordinals = [frame.get("source_frame_index") for frame in frames]
    if not all(isinstance(value, int) and value >= 0 for value in ordinals):
        raise ValueError("continuous-video frame ordinals are incomplete")
    if ordinals[:NUM_FRAMES] != list(range(ordinals[0], ordinals[0] + NUM_FRAMES)):
        raise ValueError("continuous-video Input does not contain 24 consecutive real frames")
    if ordinals[NUM_FRAMES:] != list(
        range(ordinals[NUM_FRAMES], ordinals[NUM_FRAMES] + NUM_FRAMES)
    ):
        raise ValueError("continuous-video Target does not contain 24 consecutive real frames")
    if ordinals[NUM_FRAMES - 1] >= ordinals[NUM_FRAMES]:
        raise ValueError("continuous-video Target is not later than Input")
    source_video = source.get("source_video")
    _validate_object_record(source_video, field="continuous source video")
    if (
        not isinstance(source_video.get("decoded_frame_count"), int)
        or source_video["decoded_frame_count"] <= ordinals[-1]
        or not isinstance(source_video.get("capture_clock"), dict)
    ):
        raise ValueError("continuous source-video evidence is incomplete")
    return {
        "schema": CONTINUITY_SCHEMA,
        "analysis_width": WIDTH,
        "analysis_height": HEIGHT,
        "profile": "commons-continuous-fixed-camera",
        "anchor_method": PROFILE_ANCHOR_METHOD["commons-continuous-fixed-camera"],
        "match_radius": PROFILE_MATCH_RADIUS["commons-continuous-fixed-camera"],
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
        "input_occupied_region_count": 1,
        "matched_input_region_count": 1,
        "unmatched_input_region_count": 0,
        "pot_layout_mismatch_count": 0,
        "pot_layout_mismatches": [],
        "unmatched_input_regions": [],
        "grid_definition": None,
        "status": "PASS",
    }


def _recorded_photo_continuity(source: dict[str, Any]) -> dict[str, Any]:
    frames = source["input_frames"] + source["target_frames"]
    observations = [frame.get("source_observation_index") for frame in frames]
    source_indices = [frame.get("source_frame_index") for frame in frames]
    if not all(isinstance(value, int) and value >= 0 for value in observations):
        raise ValueError("recorded-photo observation ordinals are incomplete")
    if observations[:NUM_FRAMES] != list(
        range(observations[0], observations[0] + NUM_FRAMES)
    ) or observations[NUM_FRAMES:] != list(
        range(observations[NUM_FRAMES], observations[NUM_FRAMES] + NUM_FRAMES)
    ):
        raise ValueError("recorded-photo Input or Target is not 24 consecutive observations")
    if observations[NUM_FRAMES - 1] >= observations[NUM_FRAMES]:
        raise ValueError("recorded-photo Target is not later than Input")
    if observations != [frame["capture_order"] for frame in frames]:
        raise ValueError("recorded-photo capture order differs from observation identity")
    if not all(isinstance(value, int) and value >= 0 for value in source_indices):
        raise ValueError("recorded-photo source-video ordinals are incomplete")
    if source_indices[:NUM_FRAMES] != sorted(set(source_indices[:NUM_FRAMES])) or source_indices[
        NUM_FRAMES:
    ] != sorted(set(source_indices[NUM_FRAMES:])):
        raise ValueError("recorded-photo source-video ordinals are reused or nonchronological")
    source_video = source.get("source_video")
    _validate_object_record(source_video, field="recorded-photo source video")
    if (
        not isinstance(source_video.get("decoded_frame_count"), int)
        or source_video["decoded_frame_count"] <= source_indices[-1]
        or not isinstance(source_video.get("capture_clock"), dict)
    ):
        raise ValueError("recorded-photo source-video evidence is incomplete")
    profile = "commons-recorded-photo-fixed-camera"
    return {
        "schema": CONTINUITY_SCHEMA,
        "analysis_width": WIDTH,
        "analysis_height": HEIGHT,
        "profile": profile,
        "anchor_method": PROFILE_ANCHOR_METHOD[profile],
        "match_radius": PROFILE_MATCH_RADIUS[profile],
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
        "input_occupied_region_count": 1,
        "matched_input_region_count": 1,
        "unmatched_input_region_count": 0,
        "pot_layout_mismatch_count": 0,
        "pot_layout_mismatches": [],
        "unmatched_input_regions": [],
        "grid_definition": None,
        "status": "PASS",
    }


def _germpred_annotation_continuity(source: dict[str, Any]) -> dict[str, Any]:
    _validate_germpred_capacity_evidence(source.get("capacity_evidence"))
    frames = source["input_frames"] + source["target_frames"]
    orders = [frame.get("capture_order") for frame in frames]
    window = source["capacity_evidence"]["selected_window"]
    input_first = window["input_first_ordinal"] - 1
    input_last = window["input_last_ordinal"]
    if orders[:NUM_FRAMES] != list(range(input_first, input_last)) or orders[
        NUM_FRAMES:
    ] != list(range(73, 97)):
        raise ValueError("GermPred endpoints differ from the frozen visible-sprout window")
    profile = "mendeley-annotated-petri-dish"
    return {
        "schema": CONTINUITY_SCHEMA,
        "analysis_width": WIDTH,
        "analysis_height": HEIGHT,
        "profile": profile,
        "anchor_method": PROFILE_ANCHOR_METHOD[profile],
        "match_radius": PROFILE_MATCH_RADIUS[profile],
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
        "input_occupied_region_count": 10,
        "matched_input_region_count": 10,
        "unmatched_input_region_count": 0,
        "pot_layout_mismatch_count": 0,
        "pot_layout_mismatches": [],
        "unmatched_input_regions": [],
        "grid_definition": None,
        "status": "PASS",
    }


def _measure_cropped_continuity(
    input_path: Path,
    target_path: Path,
    *,
    crop_box: list[int],
    profile: str,
) -> dict[str, Any]:
    return measure_encoded_continuity(
        input_path.read_bytes(),
        target_path.read_bytes(),
        profile=profile,
        crop_box=crop_box,
    )


def _validate_source_semantics(source: dict[str, Any], raw_root: Path) -> None:
    if source.get("input_visibility_lane") != "visible_plant":
        raise ValueError("effective sample Input must contain a human-visible plant")
    input_frames = source["input_frames"]
    target_frames = source["target_frames"]
    paths = [
        raw_root / input_frames[0]["relative_key"],
        raw_root / input_frames[-1]["relative_key"],
        raw_root / target_frames[0]["relative_key"],
        raw_root / target_frames[-1]["relative_key"],
    ]
    crop_box = source["crop_box"]
    fractions = [_green_fraction_for_crop(path, crop_box) for path in paths]
    input_first, input_last, target_first, target_last = fractions
    measured = {
        "input_first_green_fraction": input_first,
        "input_last_green_fraction": input_last,
        "target_first_green_fraction": target_first,
        "target_last_green_fraction": target_last,
        "boundary_green_delta": target_first - input_last,
        "boundary_green_ratio": target_first / max(input_last, 1e-6),
        "full_green_delta": target_last - input_first,
        "full_green_ratio": target_last / max(input_first, 1e-6),
    }
    expected = source["semantic_quality"]
    if any(
        not math.isclose(measured[key], expected[key], rel_tol=0, abs_tol=1e-12)
        for key in measured
    ):
        raise ValueError("Raw semantic growth metrics differ from the frozen inventory")
    grays = [_gray_pixels_for_crop(path, crop_box) for path in paths]
    measured_quality = {
        "input_first_last_ssim": _ssim(grays[0], grays[1]),
        "input_first_last_mad": _mad(grays[0], grays[1]),
        "target_first_last_ssim": _ssim(grays[2], grays[3]),
        "target_first_last_mad": _mad(grays[2], grays[3]),
        "full_first_last_ssim": _ssim(grays[0], grays[3]),
        "full_first_last_mad": _mad(grays[0], grays[3]),
    }
    if measured_quality != source["quality"]:
        raise ValueError("Raw cropped visual-change metrics differ from the frozen inventory")
    _validate_sample_quality(measured_quality)
    _validate_semantic_quality(
        measured,
        profile=source["semantic_profile"],
        sample_quality=measured_quality,
        horti=source["release_id"].startswith("horti-"),
    )
    profile = profile_for_release(source["release_id"])
    if profile == "commons-continuous-fixed-camera":
        continuity = _continuous_video_continuity(source)
    elif profile == "commons-recorded-photo-fixed-camera":
        continuity = _recorded_photo_continuity(source)
    elif profile == "mendeley-annotated-petri-dish":
        continuity = _germpred_annotation_continuity(source)
    else:
        continuity = _measure_cropped_continuity(
            paths[1], paths[3], crop_box=crop_box, profile=profile
        )
    if continuity != source["continuity_quality"]:
        raise ValueError("Raw pot-slot continuity metrics differ from the frozen inventory")
    _validate_continuity_quality(continuity)


def _concat_quote(path: Path) -> str:
    return "'" + str(path).replace("'", "'\\''") + "'"


def _render_frame_video(
    frames: list[dict[str, Any]],
    raw_root: Path,
    output: Path,
    *,
    crop_box: list[int] | None = None,
) -> None:
    paths = [_validate_raw_frame(frame, raw_root) for frame in frames]
    with tempfile.TemporaryDirectory(prefix="task37-frames-", dir=output.parent) as directory:
        concat = Path(directory) / "frames.txt"
        lines: list[str] = []
        for path in paths:
            lines.extend((f"file {_concat_quote(path.resolve())}", f"duration {1 / FPS:.9f}"))
        lines.append(f"file {_concat_quote(paths[-1].resolve())}")
        concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        box = crop_box or [0, 0, WIDTH, HEIGHT]
        filters: list[str] = []
        if box != [0, 0, WIDTH, HEIGHT]:
            x0, y0, x1, y1 = box
            filters.append(
                "crop="
                f"w=iw*{x1 - x0}/{WIDTH}:h=ih*{y1 - y0}/{HEIGHT}:"
                f"x=iw*{x0}/{WIDTH}:y=ih*{y0}/{HEIGHT}"
            )
        filters.extend(
            [
                f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:"
                "in_range=full:out_range=tv:flags=lanczos",
                f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black",
                "format=yuv420p",
                "setsar=1",
            ]
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat),
                "-frames:v",
                str(NUM_FRAMES),
                "-an",
                "-map_metadata",
                "-1",
                "-vf",
                ",".join(filters),
                "-r",
                str(FPS),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-y",
                str(output),
            ],
            check=True,
        )


def _temporal_window_for_source(source: dict[str, Any]) -> dict[str, float]:
    input_start = _parse_timestamp(
        source["input_frames"][0]["capture_timestamp"], field="Input first timestamp"
    )
    input_end = _parse_timestamp(
        source["input_frames"][-1]["capture_timestamp"], field="Input final timestamp"
    )
    target_start = _parse_timestamp(
        source["target_frames"][0]["capture_timestamp"], field="Target first timestamp"
    )
    target_end = _parse_timestamp(
        source["target_frames"][-1]["capture_timestamp"], field="Target final timestamp"
    )
    return {
        "input_span_seconds": (input_end - input_start).total_seconds(),
        "boundary_gap_seconds": (target_start - input_end).total_seconds(),
        "target_span_seconds": (target_end - target_start).total_seconds(),
        "endpoint_horizon_seconds": (target_end - input_end).total_seconds(),
    }


def _format_elapsed_duration(seconds: float) -> str:
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("elapsed duration must be a positive finite number of seconds")
    if seconds >= 86_400:
        scale, unit = 86_400, "day"
    elif seconds >= 3_600:
        scale, unit = 3_600, "hour"
    else:
        scale, unit = 60, "minute"
    value = f"{seconds / scale:.2f}".rstrip("0").rstrip(".")
    suffix = unit if value == "1" else f"{unit}s"
    return f"{value} {suffix}"


def _prompt_for_source(source: dict[str, Any]) -> str:
    if source["release_id"] == "commons-chronomagic-cc-by-4-v1":
        return (
            "Generate the immediately following 24 frames of this same continuous crop-growth "
            "time-lapse. The Input is 24 consecutive original frames and the Target must be the "
            "next 24 consecutive original frames with no hidden temporal gap. Preserve the exact "
            "visible plant, camera viewpoint, container, text overlays, and background."
        )
    if source.get("input_visibility_lane") != "visible_plant":
        raise ValueError("effective sample Input must contain a human-visible plant")
    timing = _temporal_window_for_source(source)
    subject = f"how the visible {source['crop']} sprouts or seedlings in the Input will look"
    return (
        f"Generate a 24-frame Target video showing {subject} during the specified later "
        "observation window. The 24 Input frames represent observations spanning "
        f"{_format_elapsed_duration(timing['input_span_seconds'])}. "
        "The first Target frame represents an observation captured "
        f"{_format_elapsed_duration(timing['boundary_gap_seconds'])} after the final Input "
        "frame; the 24 Target frames represent observations spanning "
        f"{_format_elapsed_duration(timing['target_span_seconds'])}, and the final Target "
        "frame represents an observation captured "
        f"{_format_elapsed_duration(timing['endpoint_horizon_seconds'])} after the final "
        "Input frame. "
        "Preserve the exact plants, camera viewpoint, containers, and background."
    )


def _expected_sample_id(index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def _media_metadata(path: Path, role: str) -> dict[str, Any]:
    probe = _probe(path)
    return {
        "file": f"{role}_video.mp4",
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "num_frames": probe["num_frames"],
    }


def _frame_provenance(frame: dict[str, Any]) -> dict[str, Any]:
    value = {
        key: frame[key]
        for key in (
            "release_id",
            "relative_key",
            "archive_member",
            "capture_timestamp",
            "capture_order",
            "version_id",
            "bytes",
            "sha256",
            "width",
            "height",
            "quality",
        )
    }
    for key in (
        "quality_method",
        "source_frame_index",
        "source_decoded_rgb_sha256",
    ):
        if key in frame:
            value[key] = frame[key]
    return value


def _expected_optional(source: dict[str, Any]) -> dict[str, Any]:
    timing = _temporal_window_for_source(source)
    value = {
        "release_id": source["release_id"],
        "crop": source["crop"],
        "sequence_id": source["sequence_id"],
        "camera_region": source["camera_region"],
        "raw_camera_region": source["raw_camera_region"],
        "crop_box": source["crop_box"],
        "input_phase": source["input_phase"],
        "input_visibility_lane": source["input_visibility_lane"],
        "target_stage": source["target_stage"],
        "stage_review_method": source["stage_review_method"],
        "semantic_profile": source["semantic_profile"],
        "source_block_index": source["source_block_index"],
        "selection_horizon_rounded_days": source["prompt_days"],
        "prompt_timing": {
            "semantics": (
                "immediate-consecutive-frame-continuation"
                if source["release_id"] == "commons-chronomagic-cc-by-4-v1"
                else "future-observation-window"
            ),
            **timing,
        },
        "source_block_count": source["source_block_count"],
        "reserved_middle_frame_count": source["reserved_middle_frame_count"],
        "construction_method": source["construction_method"],
        "recorded_regime": {
            "type": source["regime"]["type"],
            "summary": source["regime"]["prompt_summary"],
            "record": source["regime"]["record"],
        },
        "frame_policy": SOURCE_FRAME_POLICY,
        "quality": source["quality"],
        "semantic_quality": source["semantic_quality"],
        "continuity_quality": source["continuity_quality"],
        "input_frames": [_frame_provenance(frame) for frame in source["input_frames"]],
        "target_frames": [_frame_provenance(frame) for frame in source["target_frames"]],
        "license": source["license"],
    }
    if "source_video" in source:
        value["source_video"] = source["source_video"]
    return value


def _write_metadata(
    sample_root: Path, *, sample_id: str, source: dict[str, Any], commit: str
) -> dict[str, Any]:
    value = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": source["dataset"],
            "split": source["split"],
            "sample_id": source["source_id"],
            "uri": RAW_PREFIX + source["input_frames"][0]["relative_key"],
        },
        "media": {
            "input": _media_metadata(sample_root / "input_video.mp4", "input"),
            "target": _media_metadata(sample_root / "target_video.mp4", "target"),
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": _expected_optional(source),
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    (sample_root / "metadata.json").write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return value


def validate_generated_sample(
    sample_root: Path,
    *,
    expected_commit: str,
    expected_source: dict[str, Any] | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = sorted(path.name for path in sample_root.iterdir() if path.is_file())
    if names != sorted(FILES):
        raise ValueError(f"four-file contract mismatch: {names}")
    for name in FILES:
        path = sample_root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty required file: {path}")
    prompt = (sample_root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n") or not prompt.strip():
        raise ValueError("prompt must be non-empty and newline-terminated")
    if expected_source is not None and prompt != _prompt_for_source(expected_source) + "\n":
        raise ValueError("prompt differs from the frozen source record")

    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or sample_root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("canonical task identity mismatch")
    if metadata["pipeline"] != {
        "name": PIPELINE_NAME,
        "version": PIPELINE_VERSION,
        "commit": expected_commit,
    }:
        raise ValueError("pipeline provenance mismatch")
    for role in ("input", "target"):
        media_path = sample_root / f"{role}_video.mp4"
        expected_probe = {
            "codec_name": "h264",
            "pix_fmt": "yuv420p",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": float(FPS),
            "num_frames": NUM_FRAMES,
        }
        probe = _probe(media_path)
        if probe != expected_probe:
            raise ValueError(f"{role} media contract mismatch: {probe}")
        _full_decode(media_path)
        hashes = _decoded_frame_hashes(media_path)
        if len(hashes) != NUM_FRAMES or len(set(hashes)) != NUM_FRAMES:
            raise ValueError(f"{role} is static/repeated or not exactly 24 distinct frames")
    if expected_source is not None:
        if metadata["source"] != {
            "dataset": expected_source["dataset"],
            "split": expected_source["split"],
            "sample_id": expected_source["source_id"],
            "uri": RAW_PREFIX + expected_source["input_frames"][0]["relative_key"],
        }:
            raise ValueError("metadata source identity mismatch")
        if metadata["optional"] != _expected_optional(expected_source):
            raise ValueError("metadata temporal-source evidence mismatch")
    return metadata


def generate(
    *,
    inventory_path: Path,
    raw_root: Path,
    output_root: Path,
    num_samples: int | None,
    indices: list[int] | None,
    resume: bool,
    repository_root: Path,
) -> list[Path]:
    commit = resolve_clean_commit(repository_root)
    inventory = _load_inventory(inventory_path)
    sources = inventory["sources"]
    if (num_samples is None) == (indices is None):
        raise ValueError("select exactly one of --num-samples or --indices")
    if num_samples is not None:
        if not 1 <= num_samples <= len(sources):
            raise ValueError("--num-samples is outside the frozen cohort")
        selected = sources[:num_samples]
    else:
        assert indices is not None
        if not indices or indices != sorted(set(indices)):
            raise ValueError("--indices must be non-empty, strictly increasing, and unique")
        if indices[0] < 0 or indices[-1] >= len(sources):
            raise ValueError("--indices contains an out-of-range full-cohort index")
        selected = [sources[index] for index in indices]

    output_root.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for source in selected:
        sample_id = _expected_sample_id(source["index"])
        destination = output_root / sample_id
        if destination.exists():
            if not resume:
                raise FileExistsError(f"refusing to overwrite {destination}")
            validate_generated_sample(
                destination,
                expected_commit=commit,
                expected_source=source,
                expected_sample_id=sample_id,
            )
            generated.append(destination)
            continue

        temporary = output_root / f".{sample_id}.tmp-{os.getpid()}"
        if temporary.exists():
            raise FileExistsError(f"temporary collision: {temporary}")
        temporary.mkdir()
        try:
            _validate_source_semantics(source, raw_root)
            _render_frame_video(
                source["input_frames"],
                raw_root,
                temporary / "input_video.mp4",
                crop_box=source["crop_box"],
            )
            _render_frame_video(
                source["target_frames"],
                raw_root,
                temporary / "target_video.mp4",
                crop_box=source["crop_box"],
            )
            (temporary / "prompt.txt").write_text(
                _prompt_for_source(source) + "\n", encoding="utf-8"
            )
            _write_metadata(temporary, sample_id=sample_id, source=source, commit=commit)
            validate_generated_sample(
                temporary,
                expected_commit=commit,
                expected_source=source,
                expected_sample_id=sample_id,
            )
            temporary.rename(destination)
            generated.append(destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return generated
