"""Deterministic full-frame official-depth renderer."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from .config import (
    DEPTH_UNIT,
    HEIGHT,
    INPUT_CRF,
    INVALID_COLOR_RGB,
    INVALID_PREDICATE,
    PALETTE_COLORS_RGB,
    PALETTE_SCALE,
    PALETTE_STOPS_M,
    PRESENTATION_FPS,
    SAMPLE_FRAMES,
    TARGET_CRF,
    TARGET_LAYOUT,
    TARGET_OVERLAYS,
    VIDEO_CODEC,
    VIDEO_PIXEL_FORMAT,
    VIDEO_PRESET,
    VIDEO_THREADS,
    WIDTH,
    render_contract_sha256,
)
from .source import MaterializedWindow, sha256_file


@dataclass(frozen=True)
class CameraRecord:
    frame_id: int
    k: np.ndarray
    t_camera_to_world: np.ndarray
    height: int
    width: int
    lfl_mm: float
    cfl_mm: float
    focus_distance_m: float

    @property
    def xyz_m(self) -> np.ndarray:
        return self.t_camera_to_world[:3, 3]

    @property
    def forward_world(self) -> np.ndarray:
        return self.t_camera_to_world[:3, 2]


@dataclass(frozen=True)
class WindowSelection:
    start_frame: int
    end_frame: int
    focal_log_range: float
    pose_path_m: float

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(range(self.start_frame, self.end_frame + 1))


@dataclass(frozen=True)
class RenderStats:
    window: WindowSelection
    rgb_frame_manifest_sha256: str
    depth_frame_manifest_sha256: str
    camera_frame_manifest_sha256: str
    input_raw_frames_sha256: str
    target_raw_frames_sha256: str
    invalid_fractions_per_frame: tuple[float, ...]
    valid_depth_m_min: float
    valid_depth_m_p01: float
    valid_depth_m_median: float
    valid_depth_m_p99: float
    valid_depth_m_max: float
    lfl_mm_min: float
    lfl_mm_max: float
    cfl_mm_min: float
    cfl_mm_max: float
    fx_px_min: float
    fx_px_max: float
    pose_xyz_m_min: tuple[float, float, float]
    pose_xyz_m_max: tuple[float, float, float]

    def metadata_summary(self) -> dict[str, object]:
        return {
            "frame_window": {
                "first_frame_id": self.window.start_frame,
                "last_frame_id": self.window.end_frame,
                "frame_count": SAMPLE_FRAMES,
            },
            "source_frame_manifests": {
                "rgb_sha256": self.rgb_frame_manifest_sha256,
                "depth_sha256": self.depth_frame_manifest_sha256,
                "camera_sha256": self.camera_frame_manifest_sha256,
            },
            "camera_dynamics": {
                "focal_log_range": self.window.focal_log_range,
                "pose_path_m": self.window.pose_path_m,
                "lfl_mm_min": round(self.lfl_mm_min, 9),
                "lfl_mm_max": round(self.lfl_mm_max, 9),
                "cfl_mm_min": round(self.cfl_mm_min, 9),
                "cfl_mm_max": round(self.cfl_mm_max, 9),
                "fx_px_min": round(self.fx_px_min, 9),
                "fx_px_max": round(self.fx_px_max, 9),
                "pose_xyz_m_min": [round(value, 9) for value in self.pose_xyz_m_min],
                "pose_xyz_m_max": [round(value, 9) for value in self.pose_xyz_m_max],
            },
            "official_depth": {
                "unit": DEPTH_UNIT,
                "invalid_predicate": INVALID_PREDICATE,
                "invalid_fraction_min": round(min(self.invalid_fractions_per_frame), 12),
                "invalid_fraction_median": round(float(
                    np.median(self.invalid_fractions_per_frame)
                ), 12),
                "invalid_fraction_max": round(max(self.invalid_fractions_per_frame), 12),
                "valid_m_min": round(self.valid_depth_m_min, 9),
                "valid_m_p01": round(self.valid_depth_m_p01, 9),
                "valid_m_median": round(self.valid_depth_m_median, 9),
                "valid_m_p99": round(self.valid_depth_m_p99, 9),
                "valid_m_max": round(self.valid_depth_m_max, 9),
            },
            "render": {
                "contract_sha256": render_contract_sha256(),
                "input_raw_frames_sha256": self.input_raw_frames_sha256,
                "target_raw_frames_sha256": self.target_raw_frames_sha256,
            },
        }


def load_camera(path: Path, frame_id: int) -> CameraRecord:
    with np.load(path, allow_pickle=False) as payload:
        required = {"K", "T", "HW", "LFL", "CFL", "focus_distance"}
        if not required.issubset(payload.files):
            raise ValueError(f"camera metadata fields differ: {path}")
        k = np.asarray(payload["K"], dtype=np.float64)
        transform = np.asarray(payload["T"], dtype=np.float64)
        hw = np.asarray(payload["HW"], dtype=np.int64).reshape(-1)
        lfl = float(payload["LFL"])
        cfl = float(payload["CFL"])
        focus = float(payload["focus_distance"])
    if (
        k.shape != (3, 3)
        or transform.shape != (4, 4)
        or hw.shape != (2,)
        or tuple(int(value) for value in hw) != (HEIGHT, WIDTH)
        or not np.all(np.isfinite(k))
        or not np.all(np.isfinite(transform))
        or not all(math.isfinite(value) and value > 0 for value in (lfl, cfl, focus))
        or not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6)
        or k[0, 0] <= 0
        or k[1, 1] <= 0
    ):
        raise ValueError(f"camera metadata geometry/value contract differs: {path}")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError(f"camera-to-world rotation is not orthonormal: {path}")
    return CameraRecord(
        frame_id=frame_id,
        k=k,
        t_camera_to_world=transform,
        height=int(hw[0]),
        width=int(hw[1]),
        lfl_mm=lfl,
        cfl_mm=cfl,
        focus_distance_m=focus,
    )


def load_camera_sequence(paths: dict[int, Path]) -> tuple[CameraRecord, ...]:
    expected = tuple(range(1, 241))
    if tuple(sorted(paths)) != expected:
        raise ValueError("Task 403 camera sequence must contain exact frame IDs 0001..0240")
    return tuple(load_camera(paths[frame_id], frame_id) for frame_id in expected)


def select_dynamic_window(cameras: tuple[CameraRecord, ...]) -> WindowSelection:
    if len(cameras) != 240 or tuple(record.frame_id for record in cameras) != tuple(range(1, 241)):
        raise ValueError("Task 403 window selection requires all 240 ordered cameras")
    ranked: list[tuple[float, float, int]] = []
    for start in range(1, 241 - SAMPLE_FRAMES + 1):
        window = cameras[start - 1 : start - 1 + SAMPLE_FRAMES]
        lfl = np.asarray([record.lfl_mm for record in window], dtype=np.float64)
        xyz = np.stack([record.xyz_m for record in window])
        focal_log_range = round(float(math.log(float(lfl.max() / lfl.min()))), 12)
        pose_path_m = round(float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()), 9)
        ranked.append((focal_log_range, pose_path_m, start))
    best = max(ranked, key=lambda item: (item[0], item[1], -item[2]))
    return WindowSelection(
        start_frame=best[2],
        end_frame=best[2] + SAMPLE_FRAMES - 1,
        focal_log_range=best[0],
        pose_path_m=best[1],
    )


def depth_to_pseudocolor(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if depth.shape != (HEIGHT, WIDTH) or depth.dtype.kind != "f":
        raise ValueError("InFlux-Synth Depth must be a 720x1280 floating array")
    valid = np.isfinite(depth) & (depth > 0)
    stops = np.asarray(PALETTE_STOPS_M, dtype=np.float64)
    colors = np.asarray(PALETTE_COLORS_RGB, dtype=np.float64)
    safe = np.where(valid, depth.astype(np.float64), stops[0])
    log_depth = np.log(np.clip(safe, stops[0], stops[-1]))
    log_stops = np.log(stops)
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    for channel in range(3):
        rgb[..., channel] = np.interp(log_depth, log_stops, colors[:, channel])
    rgb[~valid] = np.asarray(INVALID_COLOR_RGB, dtype=np.float64)
    rendered = np.rint(rgb).astype(np.uint8)
    if np.any(rendered[~valid] != 0):
        raise AssertionError("invalid depth was not rendered exact black")
    return rendered, valid


def render_depth_frame(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Render official depth at native geometry with no text or dashboard overlays."""

    rgb, valid = depth_to_pseudocolor(depth)
    return np.ascontiguousarray(rgb[..., ::-1]), valid


def _encode_frames(path: Path, frames: Iterable[np.ndarray], *, crf: int) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        f"{PRESENTATION_FPS:g}",
        "-i",
        "pipe:0",
        "-an",
        "-frames:v",
        str(SAMPLE_FRAMES),
        "-c:v",
        VIDEO_CODEC,
        "-preset",
        VIDEO_PRESET,
        "-crf",
        str(crf),
        "-pix_fmt",
        VIDEO_PIXEL_FORMAT,
        "-g",
        str(int(PRESENTATION_FPS)),
        "-keyint_min",
        str(int(PRESENTATION_FPS)),
        "-sc_threshold",
        "0",
        "-threads",
        str(VIDEO_THREADS),
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-n",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    digest = hashlib.sha256()
    count = 0
    assert process.stdin is not None
    assert process.stderr is not None
    try:
        for count, frame in enumerate(frames, start=1):
            if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError("rendered video frame violates Task 403 geometry/dtype")
            digest.update(count.to_bytes(4, "big"))
            digest.update(frame.tobytes(order="C"))
            process.stdin.write(frame.tobytes(order="C"))
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(stderr.strip() or "ffmpeg encoding failed")
    if count != SAMPLE_FRAMES:
        raise ValueError(f"Task 403 encoder received {count} frames, expected {SAMPLE_FRAMES}")
    return digest.hexdigest()


def _file_manifest_sha256(paths: dict[int, Path], frame_ids: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for frame_id in frame_ids:
        digest.update(f"{frame_id:04d}\0".encode("ascii"))
        digest.update(bytes.fromhex(sha256_file(paths[frame_id])))
    return digest.hexdigest()


def render_window(
    window: MaterializedWindow,
    cameras_all: tuple[CameraRecord, ...],
    *,
    partition: str,
    scene_id: str,
    input_video: Path,
    target_video: Path,
    selection: WindowSelection,
) -> RenderStats:
    if window.frame_ids != selection.frame_ids or len(window.frame_ids) != SAMPLE_FRAMES:
        raise ValueError("materialized window differs from the selected 81-frame interval")
    cameras = tuple(cameras_all[frame_id - 1] for frame_id in window.frame_ids)

    def input_frames() -> Iterator[np.ndarray]:
        for frame_id in window.frame_ids:
            frame = cv2.imread(str(window.images[frame_id]), cv2.IMREAD_COLOR)
            if frame is None or frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError(f"publisher RGB frame differs: {window.images[frame_id]}")
            yield frame

    invalid_fractions: list[float] = []
    valid_samples: list[np.ndarray] = []
    valid_min = float("inf")
    valid_max = float("-inf")

    def target_frames() -> Iterator[np.ndarray]:
        nonlocal valid_min, valid_max
        for frame_id in window.frame_ids:
            depth = np.load(window.depths[frame_id], allow_pickle=False)
            frame, valid = render_depth_frame(depth)
            invalid_fractions.append(round(float(np.mean(~valid)), 12))
            exact_valid = np.asarray(depth[valid], dtype=np.float32)
            if exact_valid.size:
                valid_min = min(valid_min, float(exact_valid.min()))
                valid_max = max(valid_max, float(exact_valid.max()))
            sampled = np.asarray(depth[::4, ::4], dtype=np.float32)
            sampled = sampled[np.isfinite(sampled) & (sampled > 0)]
            if sampled.size:
                valid_samples.append(sampled)
            yield frame

    input_raw_digest = _encode_frames(input_video, input_frames(), crf=INPUT_CRF)
    target_raw_digest = _encode_frames(target_video, target_frames(), crf=TARGET_CRF)
    if len(invalid_fractions) != SAMPLE_FRAMES or not valid_samples:
        raise ValueError("Task 403 selected Depth arrays contain no valid depth statistics")
    values = np.concatenate(valid_samples)
    quantiles = np.quantile(values, [0.01, 0.5, 0.99])
    lfl = np.asarray([record.lfl_mm for record in cameras], dtype=np.float64)
    cfl = np.asarray([record.cfl_mm for record in cameras], dtype=np.float64)
    fx = np.asarray([record.k[0, 0] for record in cameras], dtype=np.float64)
    xyz = np.stack([record.xyz_m for record in cameras])
    return RenderStats(
        window=selection,
        rgb_frame_manifest_sha256=_file_manifest_sha256(window.images, window.frame_ids),
        depth_frame_manifest_sha256=_file_manifest_sha256(window.depths, window.frame_ids),
        camera_frame_manifest_sha256=_file_manifest_sha256(window.cameras, window.frame_ids),
        input_raw_frames_sha256=input_raw_digest,
        target_raw_frames_sha256=target_raw_digest,
        invalid_fractions_per_frame=tuple(invalid_fractions),
        valid_depth_m_min=valid_min,
        valid_depth_m_p01=float(quantiles[0]),
        valid_depth_m_median=float(quantiles[1]),
        valid_depth_m_p99=float(quantiles[2]),
        valid_depth_m_max=valid_max,
        lfl_mm_min=float(lfl.min()),
        lfl_mm_max=float(lfl.max()),
        cfl_mm_min=float(cfl.min()),
        cfl_mm_max=float(cfl.max()),
        fx_px_min=float(fx.min()),
        fx_px_max=float(fx.max()),
        pose_xyz_m_min=tuple(float(value) for value in xyz.min(axis=0)),
        pose_xyz_m_max=tuple(float(value) for value in xyz.max(axis=0)),
    )


def render_contract_json() -> str:
    return json.dumps(
        {
            "depth_unit": DEPTH_UNIT,
            "invalid_predicate": INVALID_PREDICATE,
            "palette_scale": PALETTE_SCALE,
            "palette_stops_m": PALETTE_STOPS_M,
            "palette_colors_rgb": PALETTE_COLORS_RGB,
            "invalid_color_rgb": INVALID_COLOR_RGB,
            "target_layout": TARGET_LAYOUT,
            "target_overlays": TARGET_OVERLAYS,
            "contract_sha256": render_contract_sha256(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
