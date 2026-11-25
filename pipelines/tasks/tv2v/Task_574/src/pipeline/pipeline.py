"""Bounded-memory native geometry transform and exact decoded-color checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from core.base import compute_sample_fingerprint

from .source import (
    PREFIX,
    TASK_ID,
    TASK_NAME,
    TEMPLATE,
    evaluation_mask,
    pad_bottom,
)
from .storage import inventory, validate_sample_directory
from .video import decode_audit, encode
from .world_motion import heat_colors, magnitude_from_native

TASK_ROOT = Path(__file__).resolve().parents[2]
PROMPT = (TASK_ROOT / "prompt.txt").read_text(encoding="utf-8")
VEHICLES = np.array([[160, 60, 60], [255, 127, 80], [0, 139, 139]])


def make_sample(source, candidate, destination, identity):
    destination.mkdir()
    group = candidate["scene"] + "/" + candidate["variation"]
    start, stop = candidate["start"], candidate["input_last"]
    intrinsics, poses = source.calibration(group, start, stop)
    stats = []

    def rgb_frames():
        for frame in range(start, stop + 1):
            yield pad_bottom(source.image("rgb", group, 0, frame))

    def heatmap_frames():
        for frame in range(start, stop):
            native = source.image("flow", group, 0, frame)
            depth = source.image("depth", group, 0, frame)
            classes = source.image("classes", group, 0, frame)
            mag, cam, valid = magnitude_from_native(
                depth,
                native,
                intrinsics[frame],
                poses[frame],
                poses[frame + 1],
                evaluation_mask(classes),
            )
            vehicle = np.any(
                np.all(classes[..., None, :] == VEHICLES, axis=-1), axis=-1
            )
            static = valid & ~vehicle
            if static.sum() < 10000 or valid.sum() < 10000:
                raise ValueError("insufficient valid source/background support")
            cold = float(np.mean(mag[static] <= TEMPLATE["zero_tolerance_m"]))
            if cold <= 0.995:
                raise ValueError(
                    f"camera compensation background audit failed: {group}/{frame}: {cold}"
                )
            stats.append(
                {
                    "source_frame": frame,
                    "valid_pixels": int(valid.sum()),
                    "invalid_pixels": int((~valid).sum()),
                    "static_background_pixels": int(static.sum()),
                    "static_cold_fraction": cold,
                    "background_world_quantiles_m": np.quantile(
                        mag[static], [0.5, 0.95, 0.99, 1]
                    ).tolist(),
                    "background_camera_quantiles_m": np.quantile(
                        cam[static], [0.5, 0.95, 0.99, 1]
                    ).tolist(),
                    "world_magnitude_quantiles_m": np.quantile(
                        mag[valid], [0.5, 0.95, 0.99, 1]
                    ).tolist(),
                    "warm_valid_fraction": float(np.mean(mag[valid] > 0.1)),
                    "display_saturated_fraction": float(np.mean(mag[valid] >= 1)),
                    "vehicle_valid_pixels": int((vehicle & valid).sum()),
                }
            )
            yield pad_bottom(heat_colors(mag, valid, TEMPLATE))

    encode(destination / "input_video.mp4", rgb_frames())
    target = encode(destination / "target_video.mp4", heatmap_frames(), target=True)
    (destination / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    checks = {
        "input": decode_audit(destination / "input_video.mp4", 81),
        "target": decode_audit(
            destination / "target_video.mp4", 80, target["mapped_rgb_sha256"]
        ),
    }
    first = next(a for a in source.sources["artifacts"] if a["role"] == "rgb")
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "Virtual KITTI 2.0.3",
            "split": candidate["split"],
            "sample_id": candidate["source_sample_id"],
            "uri": "s3://" + first["bucket"] + "/" + first["key"],
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 1242,
                "height": 376,
                "fps": 10,
                "num_frames": 81,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 1242,
                "height": 376,
                "fps": 10,
                "num_frames": 80,
            },
        },
        "pipeline": {"name": PREFIX, "version": "1.1.0", "commit": identity["commit"]},
        "optional": {
            "scene": candidate["scene"],
            "variation": candidate["variation"],
            "source_frames": [start, stop],
            "leakage_group": candidate["leakage_group"],
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    (destination / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    validation = validate_sample_directory(destination, identity["commit"])
    return {
        "sample_id": candidate["sample_id"],
        "candidate": candidate,
        "validation": validation,
        "media_checks": checks,
        "frame_statistics": stats,
        "objects": inventory(destination),
    }
