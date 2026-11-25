#!/usr/bin/env python3
"""Independently validate formal Task 372 samples against versioned Raw."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.catalog import catalog, load_inventory, select_candidates  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    DEPTH_RE,
    IMAGE_RE,
    _member_map,
    decode_depth,
    decode_rgb,
)
from src.pipeline.sample_io import validate_sample  # noqa: E402
from src.pipeline.sources import SourceArchiveCache  # noqa: E402


# Frozen lossy-codec acceptance bounds, calibrated on real near/broad-range and
# far-dominant TartanGround clips encoded by the task's fixed input CRF 16,
# target CRF 18, and yuv420p settings. Every frame must satisfy both bounds.
ROLE_TOLERANCES = {
    "input": {"maximum_frame_mae": 5.0, "minimum_frame_psnr_db": 28.0},
    "target": {"maximum_frame_mae": 8.5, "minimum_frame_psnr_db": 21.5},
}


def parse_indices(value: str) -> list[int]:
    result = [int(item) for item in value.split(",")]
    if result != sorted(set(result)):
        raise ValueError("--candidate-indices must be unique and strictly increasing")
    return result


def reference_depth_to_turbo(depth_m: np.ndarray) -> np.ndarray:
    """Fresh reference implementation of the frozen metric-depth rendering."""
    config = DEFAULT_CONFIG
    if depth_m.shape != (config.height, config.width) or depth_m.dtype.kind != "f":
        raise ValueError("reference depth frame violates frozen geometry/dtype")
    valid = np.isfinite(depth_m) & (depth_m > 0)
    clipped = np.clip(depth_m, config.minimum_depth_m, config.maximum_depth_m)
    normalized = (clipped - config.minimum_depth_m) / (
        config.maximum_depth_m - config.minimum_depth_m
    )
    scalar = np.rint(np.where(valid, normalized, 0.0) * 255.0).astype(np.uint8)
    rendered = np.ascontiguousarray(
        cv2.applyColorMap(scalar, cv2.COLORMAP_TURBO)[..., ::-1]
    )
    rendered[~valid] = np.asarray(config.invalid_color_rgb, dtype=np.uint8)
    return rendered


def frame_metrics(observed: np.ndarray, expected: np.ndarray) -> dict[str, float | int]:
    if observed.shape != expected.shape or observed.dtype != np.uint8:
        raise ValueError("decoded frame geometry/dtype differs from reference")
    delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    return {
        "mae": float(np.mean(delta)),
        "p99_absolute_error": float(np.quantile(delta, 0.99)),
        "maximum_absolute_error": int(delta.max()),
        "psnr_db": math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse),
    }


def compare_video(
    path: Path,
    expected_frames: Iterable[np.ndarray],
    *,
    role: str,
) -> dict[str, Any]:
    tolerance = ROLE_TOLERANCES[role]
    reader = imageio.get_reader(path)
    expected = iter(expected_frames)
    per_frame: list[dict[str, float | int]] = []
    try:
        for frame_index, observed in enumerate(reader):
            try:
                reference = next(expected)
            except StopIteration as error:
                raise ValueError(f"{role} video contains extra frame {frame_index}") from error
            metrics = frame_metrics(np.asarray(observed, dtype=np.uint8), reference)
            if metrics["mae"] > tolerance["maximum_frame_mae"]:
                raise ValueError(
                    f"{role} frame {frame_index} MAE {metrics['mae']:.6f} exceeds "
                    f"{tolerance['maximum_frame_mae']:.6f}"
                )
            if metrics["psnr_db"] < tolerance["minimum_frame_psnr_db"]:
                raise ValueError(
                    f"{role} frame {frame_index} PSNR {metrics['psnr_db']:.6f} is below "
                    f"{tolerance['minimum_frame_psnr_db']:.6f}"
                )
            per_frame.append(metrics)
    finally:
        reader.close()
    try:
        next(expected)
    except StopIteration:
        pass
    else:
        raise ValueError(f"{role} video is missing one or more reference frames")
    if not per_frame:
        raise ValueError(f"{role} video has no decoded frames")
    return {
        "frame_count": len(per_frame),
        "maximum_frame_mae": max(float(item["mae"]) for item in per_frame),
        "minimum_frame_psnr_db": min(float(item["psnr_db"]) for item in per_frame),
        "maximum_frame_p99_absolute_error": max(
            float(item["p99_absolute_error"]) for item in per_frame
        ),
        "maximum_pixel_absolute_error": max(
            int(item["maximum_absolute_error"]) for item in per_frame
        ),
        "tolerance": tolerance,
        "status": "PASS",
    }


def depth_statistics(
    depth_frames: Iterable[np.ndarray],
) -> tuple[list[np.ndarray], dict[str, Any]]:
    rendered: list[np.ndarray] = []
    invalid_fractions: list[float] = []
    valid_samples: list[np.ndarray] = []
    near_count = far_count = valid_count = 0
    config = DEFAULT_CONFIG
    for depth in depth_frames:
        valid = np.isfinite(depth) & (depth > 0)
        invalid_fractions.append(float(np.mean(~valid)))
        values = depth[valid]
        if values.size:
            valid_samples.append(values.astype(np.float32, copy=True))
            near_count += int(np.count_nonzero(values < config.minimum_depth_m))
            far_count += int(np.count_nonzero(values > config.maximum_depth_m))
            valid_count += int(values.size)
        rendered.append(reference_depth_to_turbo(depth))
    if not valid_samples or not valid_count:
        raise ValueError("formal candidate contains no valid metric depth")
    flat = np.concatenate(valid_samples)
    invalid = np.quantile(invalid_fractions, [0.0, 0.5, 1.0])
    depth_q = np.quantile(flat, [0.0, 0.5, 0.95, 1.0])
    stats = {
        "invalid_depth_fraction": {
            "minimum": round(float(invalid[0]), 12),
            "median": round(float(invalid[1]), 12),
            "maximum": round(float(invalid[2]), 12),
        },
        "clipped_valid_depth_fraction": {
            "near": round(near_count / valid_count, 12),
            "far": round(far_count / valid_count, 12),
        },
        "valid_depth_m": {
            "minimum": round(float(depth_q[0]), 6),
            "median": round(float(depth_q[1]), 6),
            "p95": round(float(depth_q[2]), 6),
            "maximum": round(float(depth_q[3]), 6),
        },
    }
    return rendered, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--candidate-indices", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    inventory = load_inventory(
        args.inventory,
        require_complete=True,
        require_raw_identity=True,
    )
    candidates = select_candidates(
        catalog(inventory),
        num_samples=None,
        candidate_indices=parse_indices(args.candidate_indices),
    )
    if not 6 <= len(candidates) <= 8:
        raise ValueError("formal Gate B validation requires 6–8 candidates")

    records: list[dict[str, Any]] = []
    for candidate in candidates:
        directory = args.output_root / candidate.sample_id
        validated = validate_sample(
            directory,
            expected_candidate=candidate,
            expected_commit=args.expected_commit,
        )
        with SourceArchiveCache(args.raw_root, work_root=args.work_root) as sources:
            image_archive, depth_archive = sources.pair(candidate)
            with zipfile.ZipFile(image_archive) as image_zip, zipfile.ZipFile(
                depth_archive
            ) as depth_zip:
                image_map = _member_map(image_zip, IMAGE_RE)
                depth_map = _member_map(depth_zip, DEPTH_RE)
                inventory_ids = tuple(
                    range(
                        int(candidate.source_row["first_frame_id"]),
                        int(candidate.source_row["last_frame_id"]) + 1,
                    )
                )
                if set(image_map) != set(depth_map) or tuple(sorted(image_map)) != inventory_ids:
                    raise ValueError(
                        f"source frame pairing drift for {candidate.source_id}"
                    )
                frame_ids = candidate.frame_ids
                input_frames = [
                    decode_rgb(image_zip.read(image_map[frame_id]))
                    for frame_id in frame_ids
                ]
                depth_frames = [
                    decode_depth(depth_zip.read(depth_map[frame_id]))
                    for frame_id in frame_ids
                ]
                target_frames, observed_stats = depth_statistics(depth_frames)
                input_result = compare_video(
                    directory / "input_video.mp4",
                    input_frames,
                    role="input",
                )
                target_result = compare_video(
                    directory / "target_video.mp4",
                    target_frames,
                    role="target",
                )
        metadata = validated["metadata"]
        optional = metadata["optional"]
        for name, expected in observed_stats.items():
            if optional[name] != expected:
                raise ValueError(
                    f"{candidate.sample_id} metadata {name} differs from independent Raw scan"
                )
        records.append(
            {
                "sample_id": candidate.sample_id,
                "candidate_index": candidate.candidate_index,
                "source_id": candidate.source_id,
                "raw": {
                    modality: candidate.source_row["archives"][modality]["raw_s3"]
                    for modality in ("image", "depth")
                },
                "depth_statistics": observed_stats,
                "input_comparison": input_result,
                "target_comparison": target_result,
                "status": "PASS",
            }
        )
        print(json.dumps({"sample_id": candidate.sample_id, "status": "PASS"}))

    report = {
        "schema": "task372-formal-validation-audit/1",
        "task_id": DEFAULT_CONFIG.task_id,
        "pipeline_commit": args.expected_commit,
        "inventory_digest": inventory["inventory_digest"],
        "candidate_indices": [candidate.candidate_index for candidate in candidates],
        "sample_count": len(records),
        "role_tolerances": ROLE_TOLERANCES,
        "records": records,
        "status": "PASS",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "sample_count": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
