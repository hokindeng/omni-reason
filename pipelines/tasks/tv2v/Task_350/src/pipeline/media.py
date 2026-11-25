from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .config import (
    FPS,
    MIN_MASK_PIXELS_PER_FRAME,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    WINDOW_FRAMES,
)
from .render import build_support, load_selected_points, render_overlay
from .source import Candidate, nearest_lidar_indices, validate_sequence


@dataclass(frozen=True)
class MediaAudit:
    camera_to_lidar_indices: tuple[int, ...]
    maximum_timestamp_delta_seconds: float
    visible_frame_count: int
    class_visible_frames: dict[int, int]
    class_point_counts: dict[int, int]
    maximum_mask_pixels: int
    input_rgb_psnr_db: float = 0.0
    target_changed_pixel_fraction: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "camera_to_lidar_indices": list(self.camera_to_lidar_indices),
            "maximum_timestamp_delta_seconds": self.maximum_timestamp_delta_seconds,
            "visible_frame_count": self.visible_frame_count,
            "class_visible_frames": {
                str(k): v for k, v in sorted(self.class_visible_frames.items())
            },
            "class_point_counts": {
                str(k): v for k, v in sorted(self.class_point_counts.items())
            },
            "maximum_mask_pixels": self.maximum_mask_pixels,
            "input_rgb_psnr_db": self.input_rgb_psnr_db,
            "target_changed_pixel_fraction": self.target_changed_pixel_fraction,
        }


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def build_frames(
    candidate: Candidate,
) -> tuple[list[np.ndarray], list[np.ndarray], MediaAudit]:
    validate_sequence(candidate.sequence_root)
    camera_root = candidate.sequence_root / "camera" / candidate.camera
    poses = _read_json(camera_root / "poses.json")
    camera_times = [
        float(value) for value in _read_json(camera_root / "timestamps.json")
    ]
    lidar_times = [
        float(value)
        for value in _read_json(candidate.sequence_root / "lidar" / "timestamps.json")
    ]
    intrinsics_raw = _read_json(camera_root / "intrinsics.json")
    intrinsics = {key: float(intrinsics_raw[key]) for key in ("fx", "fy", "cx", "cy")}
    lidar_indices_all = nearest_lidar_indices(camera_times, lidar_times)
    camera_indices = range(candidate.window_start, candidate.window_stop)
    lidar_indices = tuple(lidar_indices_all[index] for index in camera_indices)

    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    class_visible = {key: 0 for key in candidate.class_visible_frames}
    class_points = {key: 0 for key in candidate.class_visible_frames}
    visible_frames = 0
    maximum_pixels = 0
    maximum_delta = 0.0
    for camera_index, lidar_index in zip(camera_indices, lidar_indices, strict=True):
        with Image.open(camera_root / f"{camera_index:02d}.jpg") as image:
            source = image.convert("RGB")
            source_width, source_height = source.size
            input_frame = source.resize(
                (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS
            )
            points, labels = load_selected_points(candidate.sequence_root, lidar_index)
            support = build_support(
                points,
                labels,
                poses[camera_index],
                intrinsics,
                source_width=source_width,
                source_height=source_height,
            )
            target_frame = render_overlay(source, support)
        inputs.append(np.asarray(input_frame, dtype=np.uint8).copy())
        targets.append(np.asarray(target_frame, dtype=np.uint8).copy())
        if any(
            value >= MIN_MASK_PIXELS_PER_FRAME
            for value in support.pixel_counts.values()
        ):
            visible_frames += 1
        maximum_pixels = max(maximum_pixels, support.total_pixels)
        for class_id in class_visible:
            if class_id in support.masks:
                class_visible[class_id] += 1
            class_points[class_id] += support.point_counts.get(class_id, 0)
        maximum_delta = max(
            maximum_delta, abs(lidar_times[lidar_index] - camera_times[camera_index])
        )
    if len(inputs) != WINDOW_FRAMES or len(targets) != WINDOW_FRAMES:
        raise ValueError("generated frame count differs")
    return (
        inputs,
        targets,
        MediaAudit(
            lidar_indices,
            round(maximum_delta, 9),
            visible_frames,
            class_visible,
            class_points,
            maximum_pixels,
        ),
    )


def encode_frames(
    frames: list[np.ndarray], destination: Path, *, ffmpeg: str, crf: int
) -> None:
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
        "-r",
        str(int(FPS)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stderr is not None
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        diagnostic = process.stderr.read().decode("utf-8", errors="replace")
        code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if code:
        raise RuntimeError(f"ffmpeg failed: {diagnostic.strip()}")


def decode_frames(path: Path, *, ffmpeg: str) -> np.ndarray:
    completed = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = OUTPUT_WIDTH * OUTPUT_HEIGHT * 3
    if len(completed.stdout) % frame_bytes:
        raise ValueError("decoded video bytes are not frame aligned")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        -1, OUTPUT_HEIGHT, OUTPUT_WIDTH, 3
    )


def audit_round_trip(
    source_inputs: list[np.ndarray],
    source_targets: list[np.ndarray],
    input_path: Path,
    target_path: Path,
    audit: MediaAudit,
    *,
    ffmpeg: str,
) -> MediaAudit:
    decoded_input = decode_frames(input_path, ffmpeg=ffmpeg)
    decoded_target = decode_frames(target_path, ffmpeg=ffmpeg)
    if len(decoded_input) != WINDOW_FRAMES or len(decoded_target) != WINDOW_FRAMES:
        raise ValueError("encoded frame count differs")
    source_input = np.stack(source_inputs)
    source_target = np.stack(source_targets)
    delta = decoded_input.astype(np.float64) - source_input.astype(np.float64)
    mse = float(np.mean(delta * delta))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
    if psnr < 30:
        raise ValueError(f"input round-trip PSNR too low: {psnr:.3f} dB")
    changed = np.any(source_target != source_input, axis=3)
    fraction = float(np.mean(changed))
    if fraction <= 0:
        raise ValueError("target contains no overlay change")
    return replace(
        audit,
        input_rgb_psnr_db=round(psnr, 9),
        target_changed_pixel_fraction=round(fraction, 12),
    )
