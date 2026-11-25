#!/usr/bin/env python3
"""Recompute Task 9 REDS weak-positive evidence at the exact 20-frame window."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import config as defaults
from src.pipeline.pipeline import TaskPipeline, _png_geometry


def sample_index_list(value: str) -> tuple[int, ...]:
    try:
        result = tuple(
            sorted({int(item.strip()) for item in value.split(",") if item.strip()})
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample indices must be integers") from error
    if not result or result[0] < 0 or result[-1] >= defaults.EXPECTED_REDS_TOTAL:
        raise argparse.ArgumentTypeError("sample indices are outside Task 9 v5 REDS")
    return result


def sha256_digest(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise argparse.ArgumentTypeError("must be a 64-character SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be lowercase hexadecimal") from error
    if value != value.lower():
        raise argparse.ArgumentTypeError("must be lowercase hexadecimal")
    return value


def decode_png_rgb(payload: bytes, label: str) -> np.ndarray:
    width, height = _png_geometry(payload, label)
    completed = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=payload,
        check=True,
        capture_output=True,
    )
    expected = width * height * 3
    if len(completed.stdout) != expected:
        raise ValueError(f"Decoded PNG size mismatch: {label}")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(height, width, 3)


def sharpness_metrics(image: np.ndarray) -> tuple[float, float]:
    rgb = image.astype(np.float32)
    values = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ).astype(np.int32)
    center = values[1:-1, 1:-1]
    laplacian = (
        values[:-2, 1:-1]
        + values[2:, 1:-1]
        + values[1:-1, :-2]
        + values[1:-1, 2:]
        - 4 * center
    )
    gx = (
        -values[:-2, :-2]
        + values[:-2, 2:]
        - 2 * values[1:-1, :-2]
        + 2 * values[1:-1, 2:]
        - values[2:, :-2]
        + values[2:, 2:]
    )
    gy = (
        -values[:-2, :-2]
        - 2 * values[:-2, 1:-1]
        - values[:-2, 2:]
        + values[2:, :-2]
        + 2 * values[2:, 1:-1]
        + values[2:, 2:]
    )
    return float(np.var(laplacian)), float(np.mean(gx * gx + gy * gy))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--region", default=defaults.REGION)
    parser.add_argument("--raw-prefix", default=defaults.RAW_S3_URI)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--range-read", action="store_true")
    parser.add_argument("--range-cache-root", type=Path)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument(
        "--source-inventory-sha256",
        type=sha256_digest,
        required=True,
    )
    parser.add_argument("--sample-indices", type=sample_index_list, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    config = {
        "profile": args.profile,
        "region": args.region,
        "raw_s3_uri": args.raw_prefix,
        "sample_indices": args.sample_indices,
        "range_read": args.range_read,
        "strict_inventory": True,
        "repository_root": Path.cwd(),
        "source_inventory": args.source_inventory,
        "source_inventory_sha256": args.source_inventory_sha256,
    }
    if args.raw_root is not None:
        config["raw_root"] = args.raw_root
    if args.range_cache_root is not None:
        config["range_cache_root"] = args.range_cache_root
    pipeline = TaskPipeline(config)
    results = []
    for candidate in pipeline.candidates():
        input_frames, target_frames = pipeline._read_candidate_frames(candidate)
        mae_values = []
        laplacian_ratios = []
        tenengrad_ratios = []
        laplacian_improved = 0
        tenengrad_improved = 0
        byte_identical = 0
        for frame_name, input_payload, target_payload in zip(
            candidate.frame_names,
            input_frames,
            target_frames,
        ):
            if input_payload == target_payload:
                byte_identical += 1
            input_image = decode_png_rgb(
                input_payload,
                f"{candidate.source_id}/input/{frame_name}",
            )
            target_image = decode_png_rgb(
                target_payload,
                f"{candidate.source_id}/target/{frame_name}",
            )
            if input_image.shape != target_image.shape:
                raise ValueError(f"Raw geometry mismatch: {candidate.source_id}/{frame_name}")
            mae_values.append(
                float(
                    np.mean(
                        np.abs(
                            input_image.astype(np.float32)
                            - target_image.astype(np.float32)
                        )
                    )
                )
            )
            input_laplacian, input_tenengrad = sharpness_metrics(input_image)
            target_laplacian, target_tenengrad = sharpness_metrics(target_image)
            if target_laplacian > input_laplacian:
                laplacian_improved += 1
            if target_tenengrad > input_tenengrad:
                tenengrad_improved += 1
            laplacian_ratios.append(
                target_laplacian / max(input_laplacian, 1e-12)
            )
            tenengrad_ratios.append(
                target_tenengrad / max(input_tenengrad, 1e-12)
            )
        metrics = {
            "sample_id": candidate.sample_id,
            "source_id": candidate.source_id,
            "num_frames": len(candidate.frame_names),
            "byte_identical_frame_pairs": byte_identical,
            "mean_rgb_mae": float(np.mean(mae_values)),
            "laplacian_improved_frames": laplacian_improved,
            "tenengrad_improved_frames": tenengrad_improved,
            "median_laplacian_ratio": float(np.median(laplacian_ratios)),
            "median_tenengrad_ratio": float(np.median(tenengrad_ratios)),
        }
        metrics["passed"] = all(
            (
                metrics["num_frames"] == defaults.WINDOW_FRAMES,
                metrics["byte_identical_frame_pairs"] == 0,
                metrics["mean_rgb_mae"] >= 1.0,
                metrics["laplacian_improved_frames"] >= 19,
                metrics["tenengrad_improved_frames"] >= 19,
                metrics["median_laplacian_ratio"] >= 1.05,
                metrics["median_tenengrad_ratio"] >= 1.02,
            )
        )
        results.append(metrics)
    report = {
        "schema_version": "task9-v5-reds-weak-positive-audit/1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_prefix": args.raw_prefix.rstrip("/") + "/",
        "thresholds": {
            "byte_identical_frame_pairs": 0,
            "mean_rgb_mae_min": 1.0,
            "sharpness_improved_frames_min": 19,
            "median_laplacian_ratio_min": 1.05,
            "median_tenengrad_ratio_min": 1.02,
        },
        "all_passed": all(item["passed"] for item in results),
        "samples": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(args.report.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "status": "PASS" if report["all_passed"] else "FAIL",
                "report": str(args.report),
                "sha256": digest,
                "samples": len(results),
            },
            sort_keys=True,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
