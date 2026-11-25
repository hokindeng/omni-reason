"""Automated media diagnostics for local or materialized Task 130 samples."""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import cv2
import numpy as np
from core import validate_sample

from .config import PROMPT, TASK_ID, TASK_NAME


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    mse = float(np.mean((left.astype(np.float32) - right.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)


def _ssim(left: np.ndarray, right: np.ndarray) -> float:
    left_f = left.astype(np.float64)
    right_f = right.astype(np.float64)
    mean_left = float(left_f.mean())
    mean_right = float(right_f.mean())
    variance_left = float(left_f.var())
    variance_right = float(right_f.var())
    covariance = float(((left_f - mean_left) * (right_f - mean_right)).mean())
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    return (
        (2 * mean_left * mean_right + c1)
        * (2 * covariance + c2)
        / ((mean_left ** 2 + mean_right ** 2 + c1) * (variance_left + variance_right + c2))
    )


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "min": round(float(min(values)), 6),
        "p05": round(float(np.percentile(values, 5)), 6),
        "median": round(float(statistics.median(values)), 6),
        "mean": round(float(statistics.fmean(values)), 6),
        "p95": round(float(np.percentile(values, 95)), 6),
        "max": round(float(max(values)), 6),
    }


def audit_sample(sample: Path) -> dict:
    validate_sample(sample)
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError(f"wrong task metadata: {sample.name}")
    if (sample / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"non-exact prompt: {sample.name}")
    input_capture = cv2.VideoCapture(str(sample / "input_video.mp4"))
    target_capture = cv2.VideoCapture(str(sample / "target_video.mp4"))
    if not input_capture.isOpened() or not target_capture.isOpened():
        raise ValueError(f"could not open sample videos: {sample.name}")
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    input_sharpness: list[float] = []
    target_sharpness: list[float] = []
    input_temporal_delta: list[float] = []
    target_temporal_delta: list[float] = []
    luminance_delta: list[float] = []
    channel_abs_difference: list[np.ndarray] = []
    input_hashes: set[str] = set()
    target_hashes: set[str] = set()
    prior_input: np.ndarray | None = None
    prior_target: np.ndarray | None = None
    frame_count = 0
    try:
        while True:
            input_ok, input_bgr = input_capture.read()
            target_ok, target_bgr = target_capture.read()
            if input_ok != target_ok:
                raise ValueError(f"input/target decode length mismatch: {sample.name}")
            if not input_ok:
                break
            if input_bgr.shape != target_bgr.shape:
                raise ValueError(f"input/target decoded geometry mismatch: {sample.name}")
            input_gray = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2GRAY)
            target_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
            psnr_values.append(_psnr(input_bgr, target_bgr))
            ssim_values.append(_ssim(input_gray, target_gray))
            luminance_delta.append(float(target_gray.mean() - input_gray.mean()))
            channel_abs_difference.append(
                np.mean(
                    np.abs(target_bgr.astype(np.float32) - input_bgr.astype(np.float32)),
                    axis=(0, 1),
                )
            )
            input_sharpness.append(float(cv2.Laplacian(input_gray, cv2.CV_64F).var()))
            target_sharpness.append(float(cv2.Laplacian(target_gray, cv2.CV_64F).var()))
            if prior_input is not None and prior_target is not None:
                input_temporal_delta.append(
                    float(np.mean(np.abs(input_gray.astype(np.float32) - prior_input)))
                )
                target_temporal_delta.append(
                    float(np.mean(np.abs(target_gray.astype(np.float32) - prior_target)))
                )
            prior_input = input_gray.astype(np.float32)
            prior_target = target_gray.astype(np.float32)
            input_hashes.add(hashlib.sha256(input_bgr.tobytes()).hexdigest())
            target_hashes.add(hashlib.sha256(target_bgr.tobytes()).hexdigest())
            frame_count += 1
    finally:
        input_capture.release()
        target_capture.release()
    if frame_count != metadata["media"]["input"]["num_frames"]:
        raise ValueError(f"decoded frame count differs from metadata: {sample.name}")
    if frame_count != metadata["media"]["target"]["num_frames"]:
        raise ValueError(f"target decoded frame count differs from metadata: {sample.name}")
    if len(input_hashes) <= 1 or len(target_hashes) <= 1:
        raise ValueError(f"unexpected frozen video: {sample.name}")
    if not psnr_values or not input_temporal_delta:
        raise ValueError(f"insufficient frames for diagnostics: {sample.name}")
    if all(value == float("inf") for value in psnr_values):
        raise ValueError(f"input and target are identical at every decoded frame: {sample.name}")
    finite_psnr = [value for value in psnr_values if value != float("inf")]
    mean_channel_difference = np.mean(channel_abs_difference, axis=0)
    return {
        "sample_id": sample.name,
        "status": "PASS",
        "source": metadata["source"],
        "stratum": {
            "blur_capture": metadata["optional"]["blur_capture"],
            "bsd_intensity": metadata["optional"].get("bsd_intensity"),
            "num_frames": frame_count,
        },
        "media": metadata["media"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "payload_bytes": sum(
            (sample / filename).stat().st_size
            for filename in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
        ),
        "diagnostics": {
            "paired_psnr_db": _summary(finite_psnr),
            "paired_global_ssim": _summary(ssim_values),
            "input_laplacian_variance": _summary(input_sharpness),
            "target_laplacian_variance": _summary(target_sharpness),
            "input_temporal_mean_abs_delta": _summary(input_temporal_delta),
            "target_temporal_mean_abs_delta": _summary(target_temporal_delta),
            "target_minus_input_luminance": _summary(luminance_delta),
            "paired_mean_abs_channel_difference_bgr": {
                "blue": round(float(mean_channel_difference[0]), 6),
                "green": round(float(mean_channel_difference[1]), 6),
                "red": round(float(mean_channel_difference[2]), 6),
            },
            "unique_decoded_input_frames": len(input_hashes),
            "unique_decoded_target_frames": len(target_hashes),
        },
    }


def audit_samples(sample_root: Path) -> dict:
    samples = [
        path for path in sorted(Path(sample_root).iterdir())
        if path.is_dir() and path.name.startswith(f"{TASK_ID}_{TASK_NAME}_")
    ]
    if not samples:
        raise ValueError(f"no Task 130 samples found under {sample_root}")
    results = [audit_sample(sample) for sample in samples]
    fingerprints = [result["sample_fingerprint"] for result in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprint in audit set")
    return {
        "schema": "task130-gate-b-automated-audit/1",
        "status": "PASS",
        "sample_count": len(results),
        "four_file_payload_objects": len(results) * 4,
        "payload_bytes": sum(int(result["payload_bytes"]) for result in results),
        "sample_ids": [result["sample_id"] for result in results],
        "exclusions": [],
        "samples": results,
    }
