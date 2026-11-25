#!/usr/bin/env python3
"""Audit a local Task 303 Validation set without changing it."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core import validate_sample_directory  # noqa: E402
from src.pipeline.generation import (  # noqa: E402
    MASK_END_FRAME,
    MASK_START_FRAME,
    probe_browser_video,
    probe_video,
    validate_browser_video_probe,
)
from src.pipeline.start_plan import MIN_OUTSIDE_GAP_PSNR_DB  # noqa: E402


def frame_hashes(path: Path) -> list[str]:
    completed = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-an", "-f", "framemd5", "-"],
        check=True, capture_output=True, text=True,
    )
    return [line.rsplit(",", 1)[-1].strip() for line in completed.stdout.splitlines() if line and not line.startswith("#")]


def frame_psnr(input_path: Path, target_path: Path) -> list[float]:
    completed = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(input_path), "-i", str(target_path),
            "-lavfi", "[0:v][1:v]psnr=stats_file=-", "-f", "null", "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = []
    for line in completed.stdout.splitlines():
        fields = dict(item.split(":", 1) for item in line.split() if ":" in item)
        if "psnr_avg" in fields:
            values.append(float(fields["psnr_avg"]))
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    records = []
    sample_roots = sorted(path for path in args.validation_root.iterdir() if path.is_dir())
    if len(sample_roots) != 8:
        raise ValueError("formal local Validation must contain exactly 8 sample directories")
    for sample_root in sample_roots:
        validate_sample_directory(sample_root, expected_commit=args.expected_commit)
        input_path = sample_root / "input_video.mp4"
        target_path = sample_root / "target_video.mp4"
        reference_path = sample_root / "reference" / "reference_video.mp4"
        input_probe = probe_video(input_path)
        target_probe = probe_video(target_path)
        reference_probe = probe_video(reference_path)
        browser_delivery = {
            "input": probe_browser_video(input_path),
            "target": probe_browser_video(target_path),
            "reference": probe_browser_video(reference_path),
        }
        browser_compatible = True
        try:
            for delivery_probe in browser_delivery.values():
                validate_browser_video_probe(delivery_probe)
        except ValueError:
            browser_compatible = False
        input_hashes = frame_hashes(input_path)
        target_hashes = frame_hashes(target_path)
        psnr_values = frame_psnr(input_path, target_path)
        if len(psnr_values) != len(target_hashes):
            raise ValueError(f"PSNR frame count differs: {sample_root.name}")
        outside = list(range(MASK_START_FRAME)) + list(range(MASK_END_FRAME, len(target_hashes)))
        minimum_outside_psnr = min(psnr_values[index] for index in outside)
        outside_high_fidelity = minimum_outside_psnr >= MIN_OUTSIDE_GAP_PSNR_DB
        gap_hashes = input_hashes[MASK_START_FRAME:MASK_END_FRAME]
        gap_constant = len(gap_hashes) == MASK_END_FRAME - MASK_START_FRAME and len(set(gap_hashes)) == 1
        passed = input_probe == target_probe and target_probe["num_frames"] == 180 and reference_probe["num_frames"] == 180 and outside_high_fidelity and gap_constant and browser_compatible
        records.append({
            "sample_id": sample_root.name,
            "pass": passed,
            "input_target_probe_equal": input_probe == target_probe,
            "outside_gap_minimum_psnr_db": round(minimum_outside_psnr, 2),
            "outside_gap_minimum_psnr_threshold_db": MIN_OUTSIDE_GAP_PSNR_DB,
            "outside_gap_high_fidelity": outside_high_fidelity,
            "gap_frame_count": len(gap_hashes),
            "gap_frames_constant_black_candidate": gap_constant,
            "browser_compatible_h264_mp4": browser_compatible,
            "browser_delivery": browser_delivery,
            "objects": {
                relative: {"bytes": (sample_root / relative).stat().st_size, "sha256": sha256_file(sample_root / relative)}
                for relative in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", "reference/reference_video.mp4")
            },
        })
    report = {
        "schema_version": "task-303-local-validation-audit/2",
        "official": False,
        "expected_commit": args.expected_commit,
        "pass": all(item["pass"] for item in records),
        "formal_validation_unit_count": len(records),
        "machine_failed_unit_count": sum(not item["pass"] for item in records),
        "coverage_limitation": "all units come from synchronized ENIGMA-360 pair 43",
        "samples": records,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
