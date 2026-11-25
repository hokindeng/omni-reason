from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation

from .config import (
    BEV_HEIGHT,
    BEV_WIDTH,
    CLASS_COLORS,
    EGO_PIXEL_Y,
    FPS,
    HEADING_REFERENCE_CAMERA,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAX_TIME_DELTA_SECONDS,
    METRES_PER_PIXEL,
    OBSERVED_BACKGROUND,
    STATIC_OBSERVED_CLASS_IDS,
    WINDOW_FRAMES,
)
from .geometry import camera_frustum_mask, world_to_camera
from .source import Candidate, validate_candidate_source


@dataclass(frozen=True)
class MediaAudit:
    camera_to_lidar_indices: tuple[int, ...]
    camera_to_heading_indices: tuple[int, ...]
    max_time_delta_seconds: float
    max_heading_time_delta_seconds: float
    visible_point_count: int
    selected_class_point_counts: dict[int, int]
    observed_cell_fraction_final: float
    selected_cell_fraction_final: float
    input_rgb_psnr_db: float = 0.0
    target_max_interior_class_mismatch_fraction: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "camera_to_lidar_indices": list(self.camera_to_lidar_indices),
            "camera_to_heading_indices": list(self.camera_to_heading_indices),
            "max_time_delta_seconds": self.max_time_delta_seconds,
            "max_heading_time_delta_seconds": self.max_heading_time_delta_seconds,
            "visible_point_count": self.visible_point_count,
            "selected_class_point_counts": {
                str(key): value
                for key, value in sorted(self.selected_class_point_counts.items())
            },
            "observed_cell_fraction_final": self.observed_cell_fraction_final,
            "selected_cell_fraction_final": self.selected_cell_fraction_final,
            "input_rgb_psnr_db": self.input_rgb_psnr_db,
            "target_max_interior_class_mismatch_fraction": (
                self.target_max_interior_class_mismatch_fraction
            ),
        }


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _nearest_indices(
    query_times: list[float], reference_times: list[float], *, relation: str
) -> tuple[tuple[int, ...], float]:
    reference = np.asarray(reference_times, dtype=np.float64)
    indices: list[int] = []
    deltas: list[float] = []
    for timestamp in query_times:
        index = int(np.argmin(np.abs(reference - float(timestamp))))
        delta = abs(float(reference[index]) - float(timestamp))
        if delta > MAX_TIME_DELTA_SECONDS:
            raise ValueError(f"{relation} time delta {delta:.6f}s exceeds contract")
        indices.append(index)
        deltas.append(delta)
    return tuple(indices), max(deltas, default=0.0)


def _load_point_frame(sequence_root: Path, index: int) -> tuple[np.ndarray, np.ndarray]:
    stem = f"{index:02d}"
    points_frame = pd.read_pickle(sequence_root / "lidar" / f"{stem}.pkl.gz")
    labels_frame = pd.read_pickle(
        sequence_root / "annotations" / "semseg" / f"{stem}.pkl.gz"
    )
    points = points_frame[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=True)
    labels = labels_frame["class"].to_numpy(dtype=np.int16, copy=True)
    if len(points) != len(labels):
        raise ValueError(f"LiDAR/semseg row mismatch at {sequence_root.name}/{stem}")
    return points, labels


def _bev_frame(
    points_world: np.ndarray,
    labels: np.ndarray,
    current_pose: dict[str, object],
) -> tuple[np.ndarray, int, int]:
    camera = world_to_camera(points_world, current_pose)
    lateral = camera[:, 0]
    forward = camera[:, 2]
    x = np.floor(BEV_WIDTH / 2 + lateral / METRES_PER_PIXEL).astype(np.int32)
    y = np.floor(EGO_PIXEL_Y - forward / METRES_PER_PIXEL).astype(np.int32)
    valid = (x >= 0) & (x < BEV_WIDTH) & (y >= 0) & (y < BEV_HEIGHT)
    x = x[valid]
    y = y[valid]
    local_labels = labels[valid]
    observed = np.zeros((BEV_HEIGHT, BEV_WIDTH), dtype=bool)
    observed[y, x] = True
    observed = binary_dilation(observed, iterations=2)
    frame = np.zeros((BEV_HEIGHT, BEV_WIDTH, 3), dtype=np.uint8)
    frame[observed] = OBSERVED_BACKGROUND
    selected = np.zeros_like(observed)
    for class_id, color in CLASS_COLORS.items():
        mask = np.zeros_like(observed)
        class_rows = local_labels == class_id
        mask[y[class_rows], x[class_rows]] = True
        iterations = 2 if class_id in {7, 11, 12} else 1
        mask = binary_dilation(mask, iterations=iterations)
        frame[mask] = color
        selected |= mask
    return frame, int(np.count_nonzero(observed)), int(np.count_nonzero(selected))


def build_frames(
    candidate: Candidate,
) -> tuple[list[np.ndarray], list[np.ndarray], MediaAudit]:
    validate_candidate_source(candidate)
    root = candidate.sequence_root
    camera_root = root / "camera" / candidate.camera_name
    heading_root = root / "camera" / HEADING_REFERENCE_CAMERA
    poses = _read_json(camera_root / "poses.json")
    camera_times_all = _read_json(camera_root / "timestamps.json")
    heading_poses = _read_json(heading_root / "poses.json")
    heading_times_all = _read_json(heading_root / "timestamps.json")
    lidar_poses = _read_json(root / "lidar" / "poses.json")
    lidar_times = _read_json(root / "lidar" / "timestamps.json")
    intrinsics = _read_json(camera_root / "intrinsics.json")
    if (
        not isinstance(poses, list)
        or not isinstance(camera_times_all, list)
        or not isinstance(heading_poses, list)
        or not isinstance(heading_times_all, list)
        or not isinstance(lidar_poses, list)
        or not isinstance(lidar_times, list)
    ):
        raise ValueError(f"Unexpected PandaSet metadata shape for {root.name}")
    if not isinstance(intrinsics, dict):
        raise ValueError(f"Unexpected PandaSet intrinsics shape for {root.name}")
    camera_indices = range(candidate.window_start, candidate.window_stop)
    camera_times = [float(camera_times_all[index]) for index in camera_indices]
    lidar_indices, max_delta = _nearest_indices(
        camera_times,
        [float(value) for value in lidar_times],
        relation="Camera/LiDAR",
    )
    heading_indices, max_heading_delta = _nearest_indices(
        camera_times,
        [float(value) for value in heading_times_all],
        relation="Input-camera/front-heading-camera",
    )

    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    accumulated_points: list[np.ndarray] = []
    accumulated_labels: list[np.ndarray] = []
    class_counts = {class_id: 0 for class_id in CLASS_COLORS}
    visible_point_count = 0
    observed_final = 0
    selected_final = 0
    for camera_index, lidar_index, heading_index in zip(
        camera_indices, lidar_indices, heading_indices, strict=True
    ):
        image_path = camera_root / f"{camera_index:02d}.jpg"
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            image_width, image_height = rgb.size
            resized = rgb.resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.LANCZOS)
            input_frames.append(np.asarray(resized, dtype=np.uint8).copy())
        points, labels = _load_point_frame(root, lidar_index)
        pose = poses[camera_index]
        visible = camera_frustum_mask(
            points,
            pose,
            {key: float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")},
            image_width=image_width,
            image_height=image_height,
        )
        static = np.isin(labels, tuple(STATIC_OBSERVED_CLASS_IDS))
        points = points[visible & static]
        labels = labels[visible & static]
        visible_point_count += len(points)
        for class_id in class_counts:
            class_counts[class_id] += int(np.count_nonzero(labels == class_id))
        accumulated_points.append(points)
        accumulated_labels.append(labels)
        bev_pose = {
            "heading": heading_poses[heading_index]["heading"],
            "position": lidar_poses[lidar_index]["position"],
        }
        frame, observed_final, selected_final = _bev_frame(
            np.concatenate(accumulated_points),
            np.concatenate(accumulated_labels),
            bev_pose,
        )
        target_frames.append(frame)
    if len(input_frames) != WINDOW_FRAMES or len(target_frames) != WINDOW_FRAMES:
        raise ValueError("Generated frame count does not match the task contract")
    pixels = BEV_WIDTH * BEV_HEIGHT
    audit = MediaAudit(
        camera_to_lidar_indices=lidar_indices,
        camera_to_heading_indices=heading_indices,
        max_time_delta_seconds=round(max_delta, 9),
        max_heading_time_delta_seconds=round(max_heading_delta, 9),
        visible_point_count=visible_point_count,
        selected_class_point_counts=class_counts,
        observed_cell_fraction_final=round(observed_final / pixels, 12),
        selected_cell_fraction_final=round(selected_final / pixels, 12),
    )
    return input_frames, target_frames, audit


def encode_rgb_frames(
    frames: list[np.ndarray], destination: Path, *, ffmpeg: str, crf: int
) -> None:
    if not frames:
        raise ValueError("Cannot encode an empty frame list")
    height, width, channels = frames[0].shape
    if channels != 3 or width % 2 or height % 2:
        raise ValueError("H.264 input must be even-sized RGB24")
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
        f"{width}x{height}",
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
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError("All encoded frames must share uint8 RGB geometry")
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        diagnostic = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed for {destination}: {diagnostic.strip()}")


def decode_rgb_frames(
    path: Path, *, ffmpeg: str, width: int, height: int
) -> np.ndarray:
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
    frame_bytes = width * height * 3
    if len(completed.stdout) % frame_bytes:
        raise ValueError(f"Decoded byte count is not frame-aligned: {path}")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(-1, height, width, 3)


def decode_frame_count(path: Path, *, ffmpeg: str, width: int, height: int) -> int:
    return len(decode_rgb_frames(path, ffmpeg=ffmpeg, width=width, height=height))


def audit_round_trip(
    input_source: list[np.ndarray],
    target_source: list[np.ndarray],
    input_path: Path,
    target_path: Path,
    *,
    ffmpeg: str,
) -> tuple[float, float]:
    decoded_input = decode_rgb_frames(
        input_path,
        ffmpeg=ffmpeg,
        width=INPUT_WIDTH,
        height=INPUT_HEIGHT,
    )
    decoded_target = decode_rgb_frames(
        target_path,
        ffmpeg=ffmpeg,
        width=BEV_WIDTH,
        height=BEV_HEIGHT,
    )
    source_input = np.stack(input_source)
    source_target = np.stack(target_source)
    difference = decoded_input.astype(np.float64) - source_input.astype(np.float64)
    mse = float(np.mean(difference * difference))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse)
    if psnr < 30.0:
        raise ValueError(f"Input H.264 round-trip PSNR is too low: {psnr:.3f} dB")

    palette = np.asarray(
        [(0, 0, 0), OBSERVED_BACKGROUND, *CLASS_COLORS.values()],
        dtype=np.int16,
    )
    maximum = 0.0
    palette_i32 = palette.astype(np.int32)
    for source_rgb, decoded_rgb in zip(source_target, decoded_target, strict=True):
        source_delta = (
            source_rgb.astype(np.int32)[:, :, None, :] - palette_i32[None, None, :, :]
        )
        decoded_delta = (
            decoded_rgb.astype(np.int32)[:, :, None, :] - palette_i32[None, None, :, :]
        )
        source_frame = np.argmin(np.sum(source_delta * source_delta, axis=3), axis=2)
        decoded_frame = np.argmin(np.sum(decoded_delta * decoded_delta, axis=3), axis=2)
        boundary = np.zeros_like(source_frame, dtype=bool)
        boundary[1:, :] |= source_frame[1:, :] != source_frame[:-1, :]
        boundary[:-1, :] |= source_frame[:-1, :] != source_frame[1:, :]
        boundary[:, 1:] |= source_frame[:, 1:] != source_frame[:, :-1]
        boundary[:, :-1] |= source_frame[:, :-1] != source_frame[:, 1:]
        interior = ~binary_dilation(boundary, iterations=2)
        fraction = float(np.mean(source_frame[interior] != decoded_frame[interior]))
        maximum = max(maximum, fraction)
    if maximum > 0.001:
        raise ValueError(
            f"Target semantic round-trip mismatch is too high: {maximum:.8f}"
        )
    return psnr, maximum
