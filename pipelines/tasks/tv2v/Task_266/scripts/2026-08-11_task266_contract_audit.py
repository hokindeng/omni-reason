#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_stream_count(path: Path) -> int:
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", str(path)],
        text=True,
    )
    return len(json.loads(result).get("streams", []))


def decoded_metrics(input_path: Path, target_path: Path, band_fraction: float) -> dict[str, float]:
    input_capture = cv2.VideoCapture(str(input_path))
    target_capture = cv2.VideoCapture(str(target_path))
    upper_differences: list[float] = []
    band_differences: list[float] = []
    frames = 0
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("Input/Target decoded length differs")
        if not input_ok:
            break
        frames += 1
        if input_frame.shape != target_frame.shape:
            raise ValueError("Input/Target decoded geometry differs")
        height = input_frame.shape[0]
        band_start = height - max(8, int(round(height * band_fraction)))
        delta = np.abs(input_frame.astype(np.float32) - target_frame.astype(np.float32))
        upper_differences.append(float(delta[:band_start].mean()))
        band_differences.append(float(delta[band_start:].mean()))
    input_capture.release()
    target_capture.release()
    if frames == 0:
        raise ValueError("decoded sample is empty")
    return {
        "decoded_frames": frames,
        "mean_upper_abs_difference": float(np.mean(upper_differences)),
        "mean_band_abs_difference": float(np.mean(band_differences)),
        "maximum_band_abs_difference": float(np.max(band_differences)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    fingerprints: set[str] = set()
    sources: set[str] = set()
    for directory in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        metadata = validate_sample(directory, args.expected_commit)
        input_path = directory / "input_video.mp4"
        target_path = directory / "target_video.mp4"
        metrics = decoded_metrics(input_path, target_path, float(metadata["optional"]["band_fraction"]))
        if metrics["decoded_frames"] != 96:
            raise ValueError(f"unexpected frame count for {directory.name}")
        if metrics["mean_band_abs_difference"] < 5.0:
            raise ValueError(f"head-switching degradation is too weak for {directory.name}")
        if metrics["mean_upper_abs_difference"] > 2.5:
            raise ValueError(f"encoded upper-region drift is too large for {directory.name}")
        if audio_stream_count(input_path) or audio_stream_count(target_path):
            raise ValueError(f"audio stream found for {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise ValueError(f"duplicate identity for {directory.name}")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        records.append({
            "sample_id": directory.name,
            "source_sample_id": source_id,
            "degradation_stratum": metadata["optional"]["degradation_stratum"],
            "input_sha256": sha256_file(input_path),
            "target_sha256": sha256_file(target_path),
            **metrics,
            "status": "PASS",
        })
    if not records:
        raise ValueError("sample set is empty")
    report = {
        "schema_version": "task266-contract-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "checks": {
            "four_file_and_metadata_1_2": "PASS",
            "input_target_geometry_timing": "PASS",
            "bottom_band_degradation_visibility": "PASS",
            "upper_region_preservation": "PASS",
            "unique_source_and_fingerprint": "PASS",
            "audio_absent": "PASS",
        },
        "samples": records,
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "sample_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()
