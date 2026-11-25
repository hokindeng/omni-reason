#!/usr/bin/env python3
"""Independently audit Task 614 samples and manifest bindings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import sha256_file, validate_sample  # noqa: E402
from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.pipeline import load_manifest  # noqa: E402


FORCE_MASK_DILATION_PIXELS = 2
SKELETON_CODEC_TOLERANCE_PIXELS = 1
MEDIAN_TOLERANT_SKELETON_COVERAGE_MINIMUM = 0.999
MINIMUM_TOLERANT_SKELETON_COVERAGE_MINIMUM = 0.99


def decode_rgb(path: Path) -> np.ndarray:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        width, height = stream["size"]
        frames = [
            np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3)).copy()
            for frame in reader
        ]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"could not decode video: {path}")
    return np.stack(frames)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if mask.ndim != 3 or radius < 0:
        raise ValueError("mask must be frame-by-height-by-width and radius must be nonnegative")
    if radius == 0:
        return mask.copy()
    padded = np.pad(mask, ((0, 0), (radius, radius), (radius, radius)))
    result = np.zeros_like(mask)
    for y_offset in range(radius * 2 + 1):
        for x_offset in range(radius * 2 + 1):
            result |= padded[
                :,
                y_offset : y_offset + mask.shape[1],
                x_offset : x_offset + mask.shape[2],
            ]
    return result


def tolerant_symmetric_coverage(
    input_white: np.ndarray,
    target_white: np.ndarray,
    comparison_mask: np.ndarray,
    tolerance_pixels: int,
) -> np.ndarray:
    if input_white.shape != target_white.shape or input_white.shape != comparison_mask.shape:
        raise ValueError("skeleton masks must have identical shapes")
    masked_input = input_white & comparison_mask
    masked_target = target_white & comparison_mask
    input_covered = np.count_nonzero(
        masked_input & dilate_mask(masked_target, tolerance_pixels) & comparison_mask,
        axis=(1, 2),
    )
    target_covered = np.count_nonzero(
        masked_target & dilate_mask(masked_input, tolerance_pixels) & comparison_mask,
        axis=(1, 2),
    )
    white_pixels = np.count_nonzero(masked_input, axis=(1, 2)) + np.count_nonzero(
        masked_target, axis=(1, 2)
    )
    return (input_covered + target_covered) / np.maximum(white_pixels, 1)


def validate_skeleton_alignment(result: dict) -> None:
    if (
        result["median_one_pixel_tolerant_lower_frame_skeleton_coverage"]
        < MEDIAN_TOLERANT_SKELETON_COVERAGE_MINIMUM
        or result["minimum_one_pixel_tolerant_lower_frame_skeleton_coverage"]
        < MINIMUM_TOLERANT_SKELETON_COVERAGE_MINIMUM
    ):
        raise ValueError(
            "Input/Target one-pixel-tolerant lower-body skeleton alignment is below "
            "codec-aware coverage bounds"
        )


def media_alignment(input_path: Path, target_path: Path, expected_ground_y: float) -> dict:
    input_frames = decode_rgb(input_path)
    target_frames = decode_rgb(target_path)
    if input_frames.shape != target_frames.shape or input_frames.shape != (60, 512, 512, 3):
        raise ValueError("decoded Input/Target tensor contract mismatch")
    lower_input = input_frames[:, 100:, :, :]
    lower_target = target_frames[:, 100:, :, :]
    input_white = np.all(lower_input >= 180, axis=3)
    target_white = np.all(lower_target >= 180, axis=3)
    raw_intersections = np.count_nonzero(input_white & target_white, axis=(1, 2))
    raw_unions = np.count_nonzero(input_white | target_white, axis=(1, 2))
    raw_iou = raw_intersections / np.maximum(raw_unions, 1)
    target_orange_mask = (
        (target_frames[..., 0] >= 190)
        & (target_frames[..., 1] >= 70)
        & (target_frames[..., 1] <= 195)
        & (target_frames[..., 2] <= 135)
    )
    target_blue_mask = (
        (target_frames[..., 0] <= 135)
        & (target_frames[..., 1] >= 100)
        & (target_frames[..., 2] >= 180)
    )
    target_orange = np.count_nonzero(target_orange_mask)
    target_blue = np.count_nonzero(target_blue_mask)
    input_orange = np.count_nonzero(
        (input_frames[..., 0] >= 190)
        & (input_frames[..., 1] >= 70)
        & (input_frames[..., 1] <= 195)
        & (input_frames[..., 2] <= 135)
    )
    input_blue = np.count_nonzero(
        (input_frames[..., 0] <= 135)
        & (input_frames[..., 1] >= 100)
        & (input_frames[..., 2] >= 180)
    )
    ground_rgb = np.asarray((73, 87, 105), dtype=np.int16)
    ground_region = input_frames[:, 200:500, 34:479, :].astype(np.int16)
    ground_like = np.max(np.abs(ground_region - ground_rgb), axis=3) <= 28
    ground_row_scores = np.count_nonzero(ground_like, axis=2)
    detected_ground_rows = 200 + np.argmax(ground_row_scores, axis=1)
    detected_ground_min = int(np.min(detected_ground_rows))
    detected_ground_max = int(np.max(detected_ground_rows))
    force_mask = (target_orange_mask | target_blue_mask)[:, 100:, :]
    dilated_force_mask = dilate_mask(force_mask, FORCE_MASK_DILATION_PIXELS)
    skeleton_comparison_mask = ~dilated_force_mask
    masked_intersections = np.count_nonzero(
        input_white & target_white & skeleton_comparison_mask, axis=(1, 2)
    )
    masked_unions = np.count_nonzero(
        (input_white | target_white) & skeleton_comparison_mask, axis=(1, 2)
    )
    masked_iou = masked_intersections / np.maximum(masked_unions, 1)
    tolerant_coverage = tolerant_symmetric_coverage(
        input_white,
        target_white,
        skeleton_comparison_mask,
        SKELETON_CODEC_TOLERANCE_PIXELS,
    )
    result = {
        "raw_median_lower_frame_skeleton_iou": round(float(np.median(raw_iou)), 6),
        "raw_minimum_lower_frame_skeleton_iou": round(float(np.min(raw_iou)), 6),
        "median_force_masked_lower_frame_skeleton_iou": round(
            float(np.median(masked_iou)), 6
        ),
        "minimum_force_masked_lower_frame_skeleton_iou": round(
            float(np.min(masked_iou)), 6
        ),
        "median_one_pixel_tolerant_lower_frame_skeleton_coverage": round(
            float(np.median(tolerant_coverage)), 6
        ),
        "minimum_one_pixel_tolerant_lower_frame_skeleton_coverage": round(
            float(np.min(tolerant_coverage)), 6
        ),
        "force_mask_dilation_pixels": FORCE_MASK_DILATION_PIXELS,
        "skeleton_codec_tolerance_pixels": SKELETON_CODEC_TOLERANCE_PIXELS,
        "median_tolerant_skeleton_coverage_minimum": MEDIAN_TOLERANT_SKELETON_COVERAGE_MINIMUM,
        "minimum_tolerant_skeleton_coverage_minimum": MINIMUM_TOLERANT_SKELETON_COVERAGE_MINIMUM,
        "mean_absolute_rgb_difference": round(
            float(np.mean(np.abs(input_frames.astype(np.int16) - target_frames.astype(np.int16)))),
            6,
        ),
        "target_orange_pixels": int(target_orange),
        "target_blue_pixels": int(target_blue),
        "input_orange_pixels": int(input_orange),
        "input_blue_pixels": int(input_blue),
        "expected_ground_screen_y_pixels": round(float(expected_ground_y), 6),
        "detected_ground_row_min": detected_ground_min,
        "detected_ground_row_max": detected_ground_max,
        "detected_ground_row_span": detected_ground_max - detected_ground_min,
    }
    validate_skeleton_alignment(result)
    if target_orange <= input_orange + 500 or target_blue <= input_blue + 500:
        raise ValueError("Target does not contain independently detectable right/left force colors")
    if not 0 < result["mean_absolute_rgb_difference"] < 20:
        raise ValueError("Input/Target pixel difference is empty or implausibly broad")
    if detected_ground_max - detected_ground_min > 1:
        raise ValueError("decoded ground line moves by more than one codec-quantized row")
    if abs(detected_ground_min - float(expected_ground_y)) > 2.0:
        raise ValueError("decoded ground line row differs from Metadata")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    expected = {
        f"{TASK_ID}_{TASK_NAME}_{int(row['ordinal']):09d}": row
        for row in manifest["candidates"]
    }
    directories = sorted(path for path in args.samples_root.iterdir() if path.is_dir())
    observed = {path.name for path in directories}
    if observed != set(expected):
        raise SystemExit(f"sample set mismatch; missing={sorted(set(expected)-observed)} extra={sorted(observed-set(expected))}")
    max_force = 0.0
    contacts = {"right": 0, "left": 0}
    hashes: dict[str, dict[str, str]] = {}
    alignment: dict[str, dict] = {}
    for directory in directories:
        metadata = validate_sample(directory, args.expected_commit, directory.name)
        row = expected[directory.name]
        optional = metadata["optional"]
        if optional["source_identity"]["sha256"] != row["source_sha256"]:
            raise SystemExit(f"{directory.name}: source SHA mismatch")
        if optional["window"]["sampled_native_offsets"] != row["sampled_native_offsets"]:
            raise SystemExit(f"{directory.name}: sampled offsets mismatch")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
            raise SystemExit(f"{directory.name}: Prompt mismatch")
        profile = optional["force_profile"]
        max_force = max(max_force, float(profile["max_force_bw"]))
        contacts["right"] += int(profile["right_contact_output_frames"])
        contacts["left"] += int(profile["left_contact_output_frames"])
        hashes[directory.name] = {
            name: sha256_file(directory / name)
            for name in sorted(("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"))
        }
        alignment[directory.name] = media_alignment(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            float(optional["render"]["ground_screen_y_pixels"]),
        )
    report = {
        "schema": "task-614-validation-audit/2",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "manifest_sha256": sha256_file(args.manifest),
        "sample_count": len(directories),
        "sample_ids": sorted(observed),
        "max_force_bw": max_force,
        "contact_frame_totals": contacts,
        "file_sha256": hashes,
        "media_alignment": alignment,
    }
    if max_force <= 0 or not all(contacts.values()):
        raise SystemExit("cohort does not demonstrate measurable bilateral GRF coverage")
    if args.output:
        if args.output.exists():
            raise SystemExit(f"refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
