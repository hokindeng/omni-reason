#!/usr/bin/env python3
"""Fail-closed machine audit for generated Task_507 samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "reference" / "metadata_contract"))

from core.base import validate_metadata  # noqa: E402
from pipeline import config, media  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visual_metrics(input_path: Path, target_path: Path) -> dict:
    input_capture = cv2.VideoCapture(str(input_path))
    target_capture = cv2.VideoCapture(str(target_path))
    changed_ratios: list[float] = []
    mean_differences: list[float] = []
    black_background_ratios: list[float] = []
    mesh_support_ratios: list[float] = []
    mesh_channel_spans: list[float] = []
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("Input/Target decode length mismatch")
        if not input_ok:
            break
        difference = cv2.absdiff(input_frame, target_frame)
        pixel_change = np.max(difference, axis=2) >= 12
        target_max = np.max(target_frame, axis=2)
        target_min = np.min(target_frame, axis=2)
        black_background = target_max <= 12
        mesh_support = target_max >= 24
        changed_ratios.append(float(pixel_change.mean()))
        mean_differences.append(float(difference.mean()))
        black_background_ratios.append(float(black_background.mean()))
        mesh_support_ratios.append(float(mesh_support.mean()))
        if not mesh_support.any():
            raise ValueError("at least one frame lacks a visible shaded mesh")
        mesh_channel_spans.append(float(np.median((target_max - target_min)[mesh_support])))
    input_capture.release()
    target_capture.release()
    if len(changed_ratios) != config.OUTPUT_FRAMES:
        raise ValueError("decoded frame count drift")
    if min(mesh_support_ratios) < 0.002:
        raise ValueError("at least one frame has too little visible mesh support")
    if max(mesh_support_ratios) > 0.40:
        raise ValueError("mesh support is implausibly large in at least one frame")
    if float(np.median(mesh_support_ratios)) < 0.01:
        raise ValueError("median visible mesh support is too small")
    if min(black_background_ratios) < 0.60:
        raise ValueError("target is not predominantly black in at least one frame")
    if max(mesh_channel_spans) > 16.0:
        raise ValueError("target mesh is not approximately neutral light gray")
    if float(np.median(changed_ratios)) < 0.50:
        raise ValueError("target appears to retain too much source RGB")
    if float(np.median(mean_differences)) < 24.0:
        raise ValueError("Input/Target visual difference is too weak")
    return {
        "decoded_frames": len(changed_ratios),
        "changed_pixel_ratio_min": min(changed_ratios),
        "changed_pixel_ratio_median": float(np.median(changed_ratios)),
        "changed_pixel_ratio_max": max(changed_ratios),
        "mean_abs_difference_median": float(np.median(mean_differences)),
        "black_background_ratio_min": min(black_background_ratios),
        "black_background_ratio_median": float(np.median(black_background_ratios)),
        "mesh_support_ratio_min": min(mesh_support_ratios),
        "mesh_support_ratio_median": float(np.median(mesh_support_ratios)),
        "mesh_support_ratio_max": max(mesh_support_ratios),
        "mesh_channel_span_max": max(mesh_channel_spans),
    }


def audit_sample(sample_dir: Path, expected_commit: str) -> dict:
    expected_names = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    observed_names = {path.name for path in sample_dir.iterdir()}
    if observed_names != expected_names:
        raise ValueError(f"non-canonical sample payload: {sample_dir.name}")
    input_path = sample_dir / "input_video.mp4"
    target_path = sample_dir / "target_video.mp4"
    if sha256_file(input_path) == sha256_file(target_path):
        raise ValueError("Input and Target are byte-identical")
    input_info, target_info = media.assert_pair(input_path, target_path)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError("Prompt bytes drift")
    if metadata["media"]["input"]["num_frames"] != config.OUTPUT_FRAMES:
        raise ValueError("metadata frame count drift")
    return {
        "sample_id": sample_dir.name,
        "input": input_info,
        "target": target_info,
        "input_sha256": sha256_file(input_path),
        "target_sha256": sha256_file(target_path),
        "visual": visual_metrics(input_path, target_path),
        "result": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample_dirs = sorted(path for path in args.samples_root.iterdir() if path.is_dir())
    if not sample_dirs:
        raise ValueError("sample root is empty")
    results = [audit_sample(path, args.expected_commit) for path in sample_dirs]
    payload = {
        "schema": "task507-machine-audit/1",
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "samples": results,
        "result": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": "PASS", "sample_count": len(results)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
