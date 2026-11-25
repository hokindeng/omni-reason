#!/usr/bin/env python3
"""Fail-closed decoded-media census over all 10,000 Task_306 candidates."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.render import (
    _outside_mean_abs,
    _psnr,
    decode_frames,
    encode_frames,
    render_frames,
    verify_locked_runtime,
)
from src.generator.scene import construct_scene, validate_scene


def measure(candidate_index: int) -> dict[str, object]:
    scene = construct_scene(candidate_index)
    validate_scene(scene)
    rendered = render_frames(scene)
    with tempfile.TemporaryDirectory(prefix="task306-codec-census-") as temporary:
        root = Path(temporary)
        input_path = root / "input.mp4"
        target_path = root / "target.mp4"
        encode_frames(rendered.input_frames, input_path)
        encode_frames(rendered.target_frames, target_path)
        decoded_input = decode_frames(input_path)
        decoded_target = decode_frames(target_path)
        input_psnr = [
            _psnr(expected, observed)
            for expected, observed in zip(
                rendered.input_frames, decoded_input, strict=True
            )
        ]
        target_psnr = [
            _psnr(expected, observed)
            for expected, observed in zip(
                rendered.target_frames, decoded_target, strict=True
            )
        ]
        outside = [
            _outside_mean_abs(
                expected_input,
                expected_target,
                observed_input,
                observed_target,
            )
            for expected_input, expected_target, observed_input, observed_target in zip(
                rendered.input_frames,
                rendered.target_frames,
                decoded_input,
                decoded_target,
                strict=True,
            )
        ]
        return {
            "candidate_index": candidate_index,
            # Preserve the raw floats for threshold comparisons; formatting must
            # never turn a numerical failure into a pass.
            "minimum_input_psnr_db": min(input_psnr),
            "minimum_target_psnr_db": min(target_psnr),
            "minimum_combined_psnr_db": min(input_psnr + target_psnr),
            "maximum_outside_overlay_mean_abs": max(outside),
            "input_bytes": input_path.stat().st_size,
            "target_bytes": target_path.stat().st_size,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be in 1..16")
    runtime = verify_locked_runtime()
    indices = list(range(config.EXPECTED_FULL_SAMPLES))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for position, result in enumerate(
            executor.map(measure, indices, chunksize=1), start=1
        ):
            if result.get("candidate_index") != position - 1:
                raise ValueError("codec census result order differs")
            results.append(result)
            if position % 100 == 0:
                print(
                    f"measured {position}/{len(indices)}",
                    file=sys.stderr,
                    flush=True,
                )

    minimum_row = min(
        results, key=lambda item: float(item["minimum_combined_psnr_db"])
    )
    minimum_input_row = min(
        results, key=lambda item: float(item["minimum_input_psnr_db"])
    )
    minimum_target_row = min(
        results, key=lambda item: float(item["minimum_target_psnr_db"])
    )
    maximum_outside_row = max(
        results,
        key=lambda item: float(item["maximum_outside_overlay_mean_abs"]),
    )
    minimum_psnr = float(minimum_row["minimum_combined_psnr_db"])
    maximum_outside = float(
        maximum_outside_row["maximum_outside_overlay_mean_abs"]
    )
    psnr_failure_count = sum(
        float(item["minimum_combined_psnr_db"]) < config.MIN_DECODED_PSNR_DB
        for item in results
    )
    outside_failure_count = sum(
        float(item["maximum_outside_overlay_mean_abs"])
        > config.MAX_DECODED_OUTSIDE_MEAN_ABS
        for item in results
    )
    status = "PASS" if psnr_failure_count == outside_failure_count == 0 else "FAIL"
    report = {
        "schema": "task306-full-codec-quality-census/1",
        "status": status,
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "candidate_count": len(results),
        "candidate_index_range": [0, len(results) - 1],
        "codec": {
            "library": "libx264",
            "pixel_format": "yuv420p",
            "crf": config.X264_CRF,
            "all_intra": True,
        },
        "beam_palette": {
            "outer": list(config.COLORS["beam_outer"]),
            "inner": list(config.COLORS["beam_inner"]),
        },
        "minimum_required_psnr_db": config.MIN_DECODED_PSNR_DB,
        "psnr_failure_count": psnr_failure_count,
        "minimum_input_psnr_db": minimum_input_row["minimum_input_psnr_db"],
        "minimum_input_psnr_candidate_index": minimum_input_row["candidate_index"],
        "minimum_target_psnr_db": minimum_target_row["minimum_target_psnr_db"],
        "minimum_target_psnr_candidate_index": minimum_target_row[
            "candidate_index"
        ],
        "minimum_combined_psnr_db": minimum_psnr,
        "minimum_psnr_candidate_index": minimum_row["candidate_index"],
        "maximum_allowed_outside_overlay_mean_abs": (
            config.MAX_DECODED_OUTSIDE_MEAN_ABS
        ),
        "maximum_outside_overlay_mean_abs": maximum_outside,
        "outside_failure_count": outside_failure_count,
        "maximum_outside_candidate_index": maximum_outside_row[
            "candidate_index"
        ],
        "total_video_bytes": sum(
            int(item["input_bytes"]) + int(item["target_bytes"])
            for item in results
        ),
        "runtime": runtime,
        "results": results,
    }
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "results"},
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
