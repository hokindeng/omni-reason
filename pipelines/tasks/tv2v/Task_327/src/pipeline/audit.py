"""Decoded-media and native-source audits for canonical Task_327 samples."""

from __future__ import annotations

import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .pipeline import validate_task_sample
from .render import render_window
from .sources import HypersimSource, default_raw_source


def _decode(path: Path) -> list[np.ndarray]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        width, height = metadata["source_size"]
        return [
            np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3).copy()
            for frame in reader
        ]
    finally:
        reader.close()


def _distortion(decoded: list[np.ndarray], expected: list[np.ndarray]) -> dict:
    if len(decoded) != len(expected):
        raise ValueError("decoded and native-rendered frame counts differ")
    errors = np.concatenate(
        [
            np.abs(actual.astype(np.int16) - reference.astype(np.int16)).reshape(-1)
            for actual, reference in zip(decoded, expected, strict=True)
        ]
    )
    return {
        "mae": round(float(errors.mean()), 6),
        "p99_absolute_error": int(np.percentile(errors, 99)),
        "max_absolute_error": int(errors.max()),
    }


def audit_sample(
    sample_dir: Path, *, expected_commit: str, source_root: str | None = None
) -> dict:
    validate_task_sample(sample_dir, expected_commit=expected_commit)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    window = metadata["optional"]["window"]
    frames = range(window["start_frame"], window["end_frame"] + 1)
    source = HypersimSource(source_root or default_raw_source())
    try:
        raw = [
            source.read_frame(window["scene"], window["camera"], frame)
            for frame in frames
        ]
    finally:
        source.close()
    expected_input, expected_target, _ = render_window(raw)
    decoded_input = _decode(sample_dir / "input_video.mp4")
    decoded_target = _decode(sample_dir / "target_video.mp4")
    input_distortion = _distortion(decoded_input, expected_input)
    target_distortion = _distortion(decoded_target, expected_target)
    target_std = [float(frame.std()) for frame in decoded_target]
    frozen_pairs = sum(
        np.array_equal(previous, current)
        for previous, current in zip(decoded_target, decoded_target[1:])
    )
    checks = {
        "input_mae_at_most_8": input_distortion["mae"] <= 8.0,
        "input_p99_at_most_30": input_distortion["p99_absolute_error"] <= 30,
        "target_mae_at_most_5": target_distortion["mae"] <= 5.0,
        "target_p99_at_most_20": target_distortion["p99_absolute_error"] <= 20,
        "no_blank_target_frame": min(target_std) >= 0.5,
        "no_frozen_target_pair": frozen_pairs == 0,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"decoded-media audit failed for {sample_dir.name}: {failed}")
    return {
        "sample_id": sample_dir.name,
        "source_sample_id": metadata["source"]["sample_id"],
        "input_distortion": input_distortion,
        "target_distortion": target_distortion,
        "target_frame_std_min": round(min(target_std), 6),
        "frozen_target_pairs": int(frozen_pairs),
        "checks": checks,
        "status": "PASS",
    }
