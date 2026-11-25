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

from core.base import validate_sample


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_stream_count(path: Path) -> int:
    result = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "json", str(path),
        ],
        text=True,
    )
    return len(json.loads(result).get("streams", []))


def decoded_metrics(input_path: Path, target_path: Path) -> dict[str, float]:
    input_capture = cv2.VideoCapture(str(input_path))
    target_capture = cv2.VideoCapture(str(target_path))
    differences: list[float] = []
    edge_correlations: list[float] = []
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
        differences.append(float(np.mean(np.abs(input_frame.astype(np.float32) - target_frame.astype(np.float32)))))
        input_edges = cv2.Canny(cv2.cvtColor(input_frame, cv2.COLOR_BGR2GRAY), 80, 160).astype(np.float32).reshape(-1)
        target_edges = cv2.Canny(cv2.cvtColor(target_frame, cv2.COLOR_BGR2GRAY), 80, 160).astype(np.float32).reshape(-1)
        denominator = float(np.linalg.norm(input_edges) * np.linalg.norm(target_edges))
        edge_correlations.append(float(np.dot(input_edges, target_edges) / denominator) if denominator else 1.0)
    input_capture.release()
    target_capture.release()
    if frames == 0:
        raise ValueError("decoded sample is empty")
    return {
        "decoded_frames": frames,
        "mean_abs_color_difference": float(np.mean(differences)),
        "max_abs_color_difference": float(np.max(differences)),
        "minimum_edge_cosine": float(np.min(edge_correlations)),
        "mean_edge_cosine": float(np.mean(edge_correlations)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for directory in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        metadata = validate_sample(directory, args.expected_commit)
        input_path = directory / "input_video.mp4"
        target_path = directory / "target_video.mp4"
        metrics = decoded_metrics(input_path, target_path)
        if metrics["mean_abs_color_difference"] < 3.0:
            raise ValueError(f"pumping is too weak for {directory.name}")
        # Large synthetic channel gains can move Canny threshold crossings even though
        # construction is frame-aligned. This low bound catches genuine spatial drift while
        # retaining the full per-sample edge metrics for review.
        if metrics["mean_edge_cosine"] < 0.65:
            raise ValueError(f"spatial preservation failed for {directory.name}")
        if audio_stream_count(input_path) or audio_stream_count(target_path):
            raise ValueError(f"audio stream found for {directory.name}")
        records.append({
            "sample_id": directory.name,
            "source_sample_id": metadata["source"]["sample_id"],
            "degradation_stratum": metadata["optional"]["degradation_stratum"],
            "input_sha256": sha256_file(input_path),
            "target_sha256": sha256_file(target_path),
            **metrics,
            "status": "PASS",
        })
    if not records:
        raise ValueError("sample set is empty")
    report = {
        "schema_version": "task197-contract-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "checks": {
            "four_file_and_metadata_1_2": "PASS",
            "input_target_geometry_timing": "PASS",
            "pumping_visibility": "PASS",
            "spatial_preservation": "PASS",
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
