"""Deterministic TUM RGB-D future near-field occupancy pipeline."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from core import (
    TaskSample,
    compute_sample_fingerprint,
    publish_sample,
    resolve_clean_commit,
    sha256_file,
    validate_sample,
    write_sample,
)


TASK_ID = "Task_102"
TASK_NAME = "near_field_obstacle_warning"
PIPELINE_NAME = TASK_NAME
SOURCE_DATASET = "TUM RGB-D Dataset and Benchmark"
SOURCE_SPLIT = "official-freiburg3-clean-priority"
SAMPLE_PREFIX = f"{TASK_ID}_{TASK_NAME}_"


@dataclass(frozen=True)
class TimedPath:
    timestamp: float
    path: str


@dataclass(frozen=True)
class Pose:
    timestamp: float
    xyz: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class FramePoint:
    grid_tick: int
    grid_time: float
    rgb: TimedPath
    current_pose: Pose
    future_depth: TimedPath
    future_pose: Pose
    grid_rgb_delta_s: float
    current_pose_delta_s: float
    future_depth_delta_s: float
    future_pose_delta_s: float


@dataclass(frozen=True)
class Candidate:
    index: int
    sequence: str
    archive: dict[str, Any]
    sequence_root: Path
    run_index: int
    offset: int
    points: tuple[FramePoint, ...]

    @property
    def sample_id(self) -> str:
        return f"{SAMPLE_PREFIX}{self.index:09d}"

    @property
    def source_id(self) -> str:
        return (
            f"{self.sequence}:"
            f"{self.points[0].rgb.timestamp:.6f}-"
            f"{self.points[-1].rgb.timestamp:.6f}"
        )


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def parse_args() -> argparse.Namespace:
    task_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic Task_102 four-file samples from the two "
            "registered canonical TUM RGB-D Raw archives."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=task_root / "config" / "sample.json",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=Path(os.environ.get("TV2V_RAW_CACHE", "/tmp/tv2v-task102-raw-cache")),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("TV2V_OUTPUT_ROOT", "/tmp/tv2v-task102-output")),
    )
    parser.add_argument(
        "--destination-s3-uri",
        help=(
            "Optional new Validation or Final S3 root. Existing matching objects "
            "are skipped; differing objects are never overwritten."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Generate the first N deterministic candidates, including valid skips.",
    )
    parser.add_argument(
        "--pipeline-commit",
        help="Full producing Git commit; defaults to the clean repository HEAD.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Download/verify Raw and report candidate order without rendering.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Run report path; defaults to <output-root>/task102-run-report.json.",
    )
    return parser.parse_args()


def repository_root(task_root: Path) -> Path:
    result = subprocess.run(
        ["git", "-C", str(task_root), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return Path(result.stdout.strip())


def clean_producing_commit(task_root: Path, requested: str | None) -> str:
    root = repository_root(task_root)
    head = resolve_clean_commit(root)
    if requested is not None and requested != head:
        raise ValueError("--pipeline-commit must equal the clean checked-out HEAD")
    return head


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["grid_origin"] != "first-rgb":
        raise ValueError("Task_102 requires first-rgb grid origin")
    if config["future_relative_to"] != "rgb":
        raise ValueError("Task_102 future horizon must be relative to real RGB time")
    positive_fields = (
        "fps",
        "frames_per_sample",
        "window_stride_frames",
        "per_source_cap",
        "grid_step_s",
        "max_grid_to_rgb_delta_s",
        "max_association_delta_s",
        "future_horizon_s",
        "warning_distance_m",
        "depth_scale_units_per_m",
        "opacity",
        "minimum_splat_weight",
        "z_buffer_surface_tolerance_m",
    )
    for field in positive_fields:
        if float(config[field]) <= 0:
            raise ValueError(f"config.{field} must be positive")
    if config["fps"] != 10 or config["frames_per_sample"] != 120:
        raise ValueError("Task_102 formal samples must be 120 frames at 10 FPS")
    if config["projection_rasterization"] != "bilinear-splat-2x2":
        raise ValueError("Task_102 requires bilinear-splat-2x2 rasterization")
    if not 0 < config["minimum_splat_weight"] < 1:
        raise ValueError("config.minimum_splat_weight must be inside (0, 1)")
    archives = config["source_archives"]
    if not isinstance(archives, list) or len(archives) != 2:
        raise ValueError("Task_102 currently binds exactly two registered Raw archives")
    sequences = [archive["sequence"] for archive in archives]
    if sequences != sorted(sequences) or len(set(sequences)) != len(sequences):
        raise ValueError("source archives must use unique deterministic sequence order")
    return config


def s3_client():
    import boto3

    return boto3.client("s3", region_name="us-east-2")


def verified_archives(
    config: dict[str, Any],
    raw_cache: Path,
) -> list[tuple[dict[str, Any], Path]]:
    parsed = urlparse(config["raw_s3_prefix"])
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("config.raw_s3_prefix must be an S3 URI")
    bucket = parsed.netloc
    root = parsed.path.strip("/")
    archive_dir = raw_cache / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    client = s3_client()
    verified = []
    for archive in config["source_archives"]:
        path = archive_dir / archive["key"]
        if path.exists():
            if (
                path.stat().st_size != archive["bytes"]
                or sha256_file(path) != archive["sha256"]
            ):
                raise FileExistsError(
                    f"Raw cache collision differs from registered archive: {path}"
                )
        else:
            temporary = path.with_name(f".{path.name}.partial")
            if temporary.exists():
                raise FileExistsError(
                    f"Unresolved Raw partial collision; use a new cache path: {temporary}"
                )
            key = f"{root}/{archive['key']}" if root else archive["key"]
            client.download_file(
                bucket,
                key,
                str(temporary),
                ExtraArgs={"VersionId": archive["version_id"]},
            )
            if (
                temporary.stat().st_size != archive["bytes"]
                or sha256_file(temporary) != archive["sha256"]
            ):
                raise ValueError(
                    f"Downloaded Raw identity mismatch: s3://{bucket}/{key}"
                )
            temporary.rename(path)
        verified.append((archive, path))
    return verified


def _safe_tar_members(
    archive: tarfile.TarFile, destination: Path
) -> Iterable[tarfile.TarInfo]:
    destination_resolved = destination.resolve()
    for member in archive.getmembers():
        if member.issym() or member.islnk() or member.isdev():
            raise ValueError(f"Unsafe link/device member in Raw archive: {member.name}")
        target = (destination / member.name).resolve()
        if (
            target != destination_resolved
            and destination_resolved not in target.parents
        ):
            raise ValueError(f"Unsafe traversal member in Raw archive: {member.name}")
        yield member


def extracted_sequence(
    archive_record: dict[str, Any],
    archive_path: Path,
    raw_cache: Path,
) -> Path:
    extraction_root = raw_cache / "extracted" / archive_record["sha256"]
    marker = extraction_root / ".tv2v-extraction.json"
    expected_marker = {
        "archive": archive_record["key"],
        "bytes": archive_record["bytes"],
        "sha256": archive_record["sha256"],
        "sequence": archive_record["sequence"],
    }
    sequence_root = extraction_root / f"rgbd_dataset_{archive_record['sequence']}"
    if extraction_root.exists():
        if (
            not marker.is_file()
            or json.loads(marker.read_text(encoding="utf-8")) != expected_marker
            or not sequence_root.is_dir()
        ):
            raise FileExistsError(
                f"Raw extraction collision is not the registered archive: {extraction_root}"
            )
        return sequence_root
    extraction_root.parent.mkdir(parents=True, exist_ok=True)
    staging = extraction_root.with_name(f".{extraction_root.name}.extracting")
    if staging.exists():
        raise FileExistsError(
            f"Unresolved extraction collision; use a new cache path: {staging}"
        )
    staging.mkdir()
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(staging, members=_safe_tar_members(archive, staging))
        staged_sequence = staging / f"rgbd_dataset_{archive_record['sequence']}"
        if not staged_sequence.is_dir():
            raise ValueError(
                f"Archive does not contain expected sequence root: {staged_sequence.name}"
            )
        (staging / ".tv2v-extraction.json").write_text(
            json.dumps(expected_marker, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(extraction_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return sequence_root


def parse_timed_paths(path: Path) -> list[TimedPath]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) >= 2:
            rows.append(TimedPath(float(fields[0]), fields[1]))
    return sorted(rows, key=lambda row: row.timestamp)


def parse_poses(path: Path) -> list[Pose]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) >= 8:
            rows.append(
                Pose(
                    timestamp=float(fields[0]),
                    xyz=(float(fields[1]), float(fields[2]), float(fields[3])),
                    quaternion_xyzw=(
                        float(fields[4]),
                        float(fields[5]),
                        float(fields[6]),
                        float(fields[7]),
                    ),
                )
            )
    return sorted(rows, key=lambda row: row.timestamp)


def nearest(rows: list[Any], timestamp: float) -> tuple[Any, float] | None:
    if not rows:
        return None
    times = [row.timestamp for row in rows]
    index = bisect.bisect_left(times, timestamp)
    candidates = [item for item in (index - 1, index) if 0 <= item < len(rows)]
    selected = min(
        candidates,
        key=lambda item: (abs(times[item] - timestamp), times[item]),
    )
    return rows[selected], abs(times[selected] - timestamp)


def rows_within(
    rows: list[TimedPath],
    timestamp: float,
    delta: float,
) -> list[TimedPath]:
    times = [row.timestamp for row in rows]
    left = bisect.bisect_left(times, timestamp - delta)
    right = bisect.bisect_right(times, timestamp + delta)
    return rows[left:right]


def frame_points(
    sequence_root: Path,
    config: dict[str, Any],
) -> list[FramePoint]:
    rgbs = parse_timed_paths(sequence_root / "rgb.txt")
    depths = parse_timed_paths(sequence_root / "depth.txt")
    poses = parse_poses(sequence_root / "groundtruth.txt")
    if not rgbs or not depths or not poses:
        return []
    start = max(rgbs[0].timestamp, poses[0].timestamp)
    end = min(
        rgbs[-1].timestamp,
        poses[-1].timestamp,
        depths[-1].timestamp - config["future_horizon_s"],
    )
    first_rgb = bisect.bisect_left([row.timestamp for row in rgbs], start)
    if first_rgb >= len(rgbs):
        return []
    origin = rgbs[first_rgb].timestamp
    count = math.floor((end - origin + 1e-9) / config["grid_step_s"]) + 1
    points = []
    used_rgb_timestamps: set[float] = set()
    for grid_tick in range(max(0, count)):
        grid_time = origin + grid_tick * config["grid_step_s"]
        candidates = []
        for rgb in rows_within(
            rgbs,
            grid_time,
            config["max_grid_to_rgb_delta_s"],
        ):
            if rgb.timestamp in used_rgb_timestamps:
                continue
            current_pose_match = nearest(poses, rgb.timestamp)
            future_time = rgb.timestamp + config["future_horizon_s"]
            future_depth_match = nearest(depths, future_time)
            future_pose_match = nearest(poses, future_time)
            if (
                current_pose_match is None
                or future_depth_match is None
                or future_pose_match is None
            ):
                continue
            current_pose, current_pose_delta = current_pose_match
            future_depth, future_depth_delta = future_depth_match
            future_pose, future_pose_delta = future_pose_match
            if (
                max(
                    current_pose_delta,
                    future_depth_delta,
                    future_pose_delta,
                )
                > config["max_association_delta_s"] + 1e-12
            ):
                continue
            candidates.append(
                (
                    abs(rgb.timestamp - grid_time),
                    current_pose_delta,
                    future_depth_delta,
                    future_pose_delta,
                    rgb.timestamp,
                    rgb,
                    current_pose,
                    future_depth,
                    future_pose,
                )
            )
        if not candidates:
            continue
        (
            grid_rgb_delta,
            current_pose_delta,
            future_depth_delta,
            future_pose_delta,
            _,
            rgb,
            current_pose,
            future_depth,
            future_pose,
        ) = min(candidates)
        used_rgb_timestamps.add(rgb.timestamp)
        points.append(
            FramePoint(
                grid_tick=grid_tick,
                grid_time=grid_time,
                rgb=rgb,
                current_pose=current_pose,
                future_depth=future_depth,
                future_pose=future_pose,
                grid_rgb_delta_s=grid_rgb_delta,
                current_pose_delta_s=current_pose_delta,
                future_depth_delta_s=future_depth_delta,
                future_pose_delta_s=future_pose_delta,
            )
        )
    return points


def continuous_runs(points: list[FramePoint]) -> list[list[FramePoint]]:
    runs: list[list[FramePoint]] = []
    for point in points:
        if not runs or point.grid_tick != runs[-1][-1].grid_tick + 1:
            runs.append([point])
        else:
            runs[-1].append(point)
    return runs


def discover_candidates(
    sources: list[tuple[dict[str, Any], Path]],
    config: dict[str, Any],
) -> list[Candidate]:
    preliminary = []
    for archive, sequence_root in sorted(
        sources,
        key=lambda item: item[0]["sequence"],
    ):
        runs = continuous_runs(frame_points(sequence_root, config))
        selected = []
        for run_index, run in enumerate(runs):
            for offset in range(
                0,
                len(run) - config["frames_per_sample"] + 1,
                config["window_stride_frames"],
            ):
                points = tuple(run[offset : offset + config["frames_per_sample"]])
                selected.append(
                    (
                        archive,
                        sequence_root,
                        run_index,
                        offset,
                        points,
                    )
                )
                if len(selected) >= config["per_source_cap"]:
                    break
            if len(selected) >= config["per_source_cap"]:
                break
        preliminary.extend(selected)
    return [
        Candidate(
            index=index,
            sequence=archive["sequence"],
            archive=archive,
            sequence_root=sequence_root,
            run_index=run_index,
            offset=offset,
            points=points,
        )
        for index, (
            archive,
            sequence_root,
            run_index,
            offset,
            points,
        ) in enumerate(preliminary)
    ]


def quaternion_rotation_matrix(quaternion_xyzw: tuple[float, ...]) -> np.ndarray:
    x, y, z, w = quaternion_xyzw
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0:
        raise ValueError("TUM pose contains a zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray(
        [
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ],
            [
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ],
            [
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def risk_colors(depth_m: np.ndarray) -> np.ndarray:
    colors = np.empty((len(depth_m), 3), dtype=np.float32)
    red = depth_m <= 0.6
    middle = (depth_m > 0.6) & (depth_m <= 0.9)
    far = depth_m > 0.9
    colors[red] = (255, 0, 0)
    if middle.any():
        amount = ((depth_m[middle] - 0.6) / 0.3)[:, None]
        colors[middle] = (
            np.asarray([255, 0, 0]) * (1 - amount) + np.asarray([255, 255, 0]) * amount
        )
    if far.any():
        amount = np.clip((depth_m[far] - 0.9) / 0.3, 0, 1)[:, None]
        colors[far] = (
            np.asarray([255, 255, 0]) * (1 - amount) + np.asarray([0, 255, 0]) * amount
        )
    return colors


def bilinear_splat_zbuffer(
    projected_u_float: np.ndarray,
    projected_v_float: np.ndarray,
    z_current: np.ndarray,
    source_depth: np.ndarray,
    *,
    width: int,
    height: int,
    minimum_weight: float,
    surface_tolerance_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize measured points with antialiased 2x2 splats and a depth guard."""
    base_u = np.floor(projected_u_float).astype(np.int32)
    base_v = np.floor(projected_v_float).astype(np.int32)
    fraction_u = projected_u_float - base_u
    fraction_v = projected_v_float - base_v
    neighbor_u = np.concatenate((base_u, base_u + 1, base_u, base_u + 1))
    neighbor_v = np.concatenate((base_v, base_v, base_v + 1, base_v + 1))
    weights = np.concatenate(
        (
            (1.0 - fraction_u) * (1.0 - fraction_v),
            fraction_u * (1.0 - fraction_v),
            (1.0 - fraction_u) * fraction_v,
            fraction_u * fraction_v,
        )
    )
    candidate_z = np.tile(z_current, 4)
    candidate_source_depth = np.tile(source_depth, 4)
    keep = (
        (weights >= minimum_weight)
        & (neighbor_u >= 0)
        & (neighbor_u < width)
        & (neighbor_v >= 0)
        & (neighbor_v < height)
    )
    neighbor_u = neighbor_u[keep]
    neighbor_v = neighbor_v[keep]
    weights = weights[keep]
    candidate_z = candidate_z[keep]
    candidate_source_depth = candidate_source_depth[keep]
    linear = neighbor_v * width + neighbor_u

    nearest_z = np.full(height * width, np.inf, dtype=np.float64)
    np.minimum.at(nearest_z, linear, candidate_z)
    same_surface = candidate_z <= nearest_z[linear] + surface_tolerance_m
    linear = linear[same_surface]
    weights = weights[same_surface]
    candidate_source_depth = candidate_source_depth[same_surface]

    coverage = np.zeros(height * width, dtype=np.float64)
    weighted_colors = np.zeros((height * width, 3), dtype=np.float64)
    colors = risk_colors(candidate_source_depth).astype(np.float64)
    np.add.at(coverage, linear, weights)
    np.add.at(weighted_colors, linear, colors * weights[:, None])
    painted = np.flatnonzero(coverage > 0)
    normalized_colors = weighted_colors[painted] / coverage[painted, None]
    return painted, normalized_colors, np.minimum(coverage[painted], 1.0)


def future_occupancy_overlay(
    rgb: np.ndarray,
    future_depth_raw: np.ndarray,
    current_pose: Pose,
    future_pose: Pose,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, int]]:
    height, width = rgb.shape[:2]
    if future_depth_raw.shape != (height, width):
        raise ValueError("RGB and future depth geometry do not match")
    depth_m = future_depth_raw.astype(np.float64) / config["depth_scale_units_per_m"]
    valid = (future_depth_raw > 0) & (depth_m <= config["warning_distance_m"])
    source_v, source_u = np.nonzero(valid)
    if not len(source_u):
        return rgb.copy(), {
            "source_near_pixels": 0,
            "projected_pixels": 0,
            "antialiased_edge_pixels": 0,
        }
    intrinsics = config["intrinsics"]
    z_future = depth_m[source_v, source_u]
    x_future = (source_u - intrinsics["cx"]) * z_future / intrinsics["fx"]
    y_future = (source_v - intrinsics["cy"]) * z_future / intrinsics["fy"]
    future_points = np.stack([x_future, y_future, z_future], axis=0)
    future_rotation = quaternion_rotation_matrix(future_pose.quaternion_xyzw)
    current_rotation = quaternion_rotation_matrix(current_pose.quaternion_xyzw)
    future_translation = np.asarray(future_pose.xyz, dtype=np.float64)[:, None]
    current_translation = np.asarray(current_pose.xyz, dtype=np.float64)[:, None]
    world_points = future_rotation @ future_points + future_translation
    current_points = current_rotation.T @ (world_points - current_translation)
    z_current = current_points[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        projected_u_float = (
            intrinsics["fx"] * current_points[0] / z_current + intrinsics["cx"]
        )
        projected_v_float = (
            intrinsics["fy"] * current_points[1] / z_current + intrinsics["cy"]
        )
    finite = (
        np.isfinite(z_current)
        & np.isfinite(projected_u_float)
        & np.isfinite(projected_v_float)
        & (z_current > 0)
    )
    projected_u_float = projected_u_float[finite]
    projected_v_float = projected_v_float[finite]
    z_current = z_current[finite]
    source_depth = z_future[finite]
    near_frame = (
        (projected_u_float > -1.0)
        & (projected_u_float < width)
        & (projected_v_float > -1.0)
        & (projected_v_float < height)
    )
    linear, colors, coverage = bilinear_splat_zbuffer(
        projected_u_float[near_frame],
        projected_v_float[near_frame],
        z_current[near_frame],
        source_depth[near_frame],
        width=width,
        height=height,
        minimum_weight=config["minimum_splat_weight"],
        surface_tolerance_m=config["z_buffer_surface_tolerance_m"],
    )
    output = rgb.reshape(-1, 3).astype(np.float32)
    alpha = (config["opacity"] * coverage).astype(np.float32)[:, None]
    output[linear] = (
        output[linear] * (1.0 - alpha) + colors.astype(np.float32) * alpha
    )
    return (
        np.round(output).clip(0, 255).astype(np.uint8).reshape(height, width, 3),
        {
            "source_near_pixels": int(valid.sum()),
            "projected_pixels": int(len(linear)),
            "antialiased_edge_pixels": int(np.count_nonzero(coverage < 1.0)),
        },
    )


def write_video(path: Path, frames: Iterable[np.ndarray], fps: int) -> None:
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=None,
        ffmpeg_params=[
            "-map_metadata",
            "-1",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
        ],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def validate_task_record(
    record: dict[str, Any],
    candidate: Candidate,
    config: dict[str, Any],
) -> None:
    """Apply Task_102-specific constraints after the shared four-file checks."""
    metadata = record["metadata"]
    if metadata["sample_id"] != candidate.sample_id:
        raise ValueError("Task_102 sample ID does not match candidate order")
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata.task does not identify canonical Task_102")
    expected_uri = (
        f"{config['raw_s3_prefix'].rstrip('/')}/"
        f"{candidate.archive['key']}"
        f"?versionId={candidate.archive['version_id']}"
    )
    if metadata["source"] != {
        "dataset": SOURCE_DATASET,
        "split": SOURCE_SPLIT,
        "sample_id": candidate.source_id,
        "uri": expected_uri,
    }:
        raise ValueError("metadata.source does not match the deterministic candidate")
    if record["prompt"] != config["prompt"]:
        raise ValueError("prompt.txt does not match the exact Task_102 Prompt")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if (
            media["width"] != 640
            or media["height"] != 480
            or media["fps"] != config["fps"]
            or media["num_frames"] != config["frames_per_sample"]
        ):
            raise ValueError(f"Task_102 {role} media facts are not canonical")
    optional = metadata["optional"]
    if list(optional) != [
        "sequence",
        "window",
        "observed_alignment_ms",
        "risk_content",
    ]:
        raise ValueError("Task_102 optional facts are not in canonical order")
    if optional["sequence"] != candidate.sequence:
        raise ValueError("Task_102 optional.sequence does not match source")
    alignment = optional["observed_alignment_ms"]
    if list(alignment) != [
        "grid_to_current_rgb_ms",
        "current_rgb_to_pose_ms",
        "future_time_to_depth_ms",
        "future_time_to_pose_ms",
    ]:
        raise ValueError("Task_102 observed alignment facts are not canonical")
    if alignment["grid_to_current_rgb_ms"] > (
        config["max_grid_to_rgb_delta_s"] * 1000 + 1e-6
    ):
        raise ValueError("Task_102 RGB grid tolerance was exceeded")
    for field in (
        "current_rgb_to_pose_ms",
        "future_time_to_depth_ms",
        "future_time_to_pose_ms",
    ):
        if alignment[field] > config["max_association_delta_s"] * 1000 + 1e-6:
            raise ValueError(f"Task_102 association tolerance was exceeded: {field}")
    risk = optional["risk_content"]
    if list(risk) != [
        "stratum",
        "source_near_pixel_fraction",
        "projected_overlay_pixel_fraction",
        "antialiased_edge_pixel_fraction",
    ]:
        raise ValueError("Task_102 risk content facts are not canonical")
    near_fraction = risk["source_near_pixel_fraction"]
    projected_fraction = risk["projected_overlay_pixel_fraction"]
    edge_fraction = risk["antialiased_edge_pixel_fraction"]
    if not (
        0.0 <= near_fraction <= 1.0
        and 0.0 <= projected_fraction <= 1.0
        and 0.0 <= edge_fraction <= projected_fraction
    ):
        raise ValueError("Task_102 risk fractions must be inside [0, 1]")
    expected_stratum = (
        "negative-heavy"
        if near_fraction < 0.10
        else "positive-heavy"
        if near_fraction > 0.90
        else "mixed-near-field-boundary"
    )
    if risk["stratum"] != expected_stratum:
        raise ValueError("Task_102 risk stratum does not match measured content")


def render_candidate(
    candidate: Candidate,
    config: dict[str, Any],
    producing_commit: str,
    output_root: Path,
) -> tuple[Path, dict[str, Any]]:
    existing = output_root / candidate.sample_id
    if existing.exists():
        record = validate_sample(existing, expected_commit=producing_commit)
        try:
            validate_task_record(record, candidate, config)
        except ValueError as error:
            raise FileExistsError(
                f"Local sample collision is not the deterministic candidate: {existing}"
            ) from error
        return existing, {
            "sample_id": candidate.sample_id,
            "status": "skipped-valid-local",
            "risk": record["metadata"]["optional"]["risk_content"],
        }

    workspace = Path(tempfile.mkdtemp(prefix=f"{candidate.sample_id}.render."))
    input_path = workspace / "input_video.mp4"
    target_path = workspace / "target_video.mp4"
    input_frames = []
    target_frames = []
    source_near_pixels = 0
    projected_pixels = 0
    antialiased_edge_pixels = 0
    total_pixels = 0
    for point in candidate.points:
        rgb_path = candidate.sequence_root / point.rgb.path
        depth_path = candidate.sequence_root / point.future_depth.path
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        future_depth = np.asarray(Image.open(depth_path), dtype=np.uint16)
        target, frame_stats = future_occupancy_overlay(
            rgb,
            future_depth,
            point.current_pose,
            point.future_pose,
            config,
        )
        input_frames.append(rgb)
        target_frames.append(target)
        source_near_pixels += frame_stats["source_near_pixels"]
        projected_pixels += frame_stats["projected_pixels"]
        antialiased_edge_pixels += frame_stats["antialiased_edge_pixels"]
        total_pixels += rgb.shape[0] * rgb.shape[1]
    write_video(input_path, input_frames, config["fps"])
    write_video(target_path, target_frames, config["fps"])

    near_fraction = source_near_pixels / total_pixels
    projected_fraction = projected_pixels / total_pixels
    if near_fraction < 0.10:
        stratum = "negative-heavy"
    elif near_fraction > 0.90:
        stratum = "positive-heavy"
    else:
        stratum = "mixed-near-field-boundary"
    max_deltas = {
        "grid_to_current_rgb_ms": round(
            max(point.grid_rgb_delta_s for point in candidate.points) * 1000,
            6,
        ),
        "current_rgb_to_pose_ms": round(
            max(point.current_pose_delta_s for point in candidate.points) * 1000,
            6,
        ),
        "future_time_to_depth_ms": round(
            max(point.future_depth_delta_s for point in candidate.points) * 1000,
            6,
        ),
        "future_time_to_pose_ms": round(
            max(point.future_pose_delta_s for point in candidate.points) * 1000,
            6,
        ),
    }
    optional = {
        "sequence": candidate.sequence,
        "window": {
            "start_rgb_timestamp_s": round(candidate.points[0].rgb.timestamp, 6),
            "end_rgb_timestamp_s": round(candidate.points[-1].rgb.timestamp, 6),
            "start_grid_timestamp_s": round(candidate.points[0].grid_time, 6),
            "end_grid_timestamp_s": round(candidate.points[-1].grid_time, 6),
        },
        "observed_alignment_ms": max_deltas,
        "risk_content": {
            "stratum": stratum,
            "source_near_pixel_fraction": round(near_fraction, 8),
            "projected_overlay_pixel_fraction": round(projected_fraction, 8),
            "antialiased_edge_pixel_fraction": round(
                antialiased_edge_pixels / total_pixels,
                8,
            ),
        },
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.source_id,
            "uri": (
                f"{config['raw_s3_prefix'].rstrip('/')}/"
                f"{candidate.archive['key']}"
                f"?versionId={candidate.archive['version_id']}"
            ),
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": int(input_frames[0].shape[1]),
                "height": int(input_frames[0].shape[0]),
                "fps": config["fps"],
                "num_frames": len(input_frames),
            },
            "target": {
                "file": "target_video.mp4",
                "width": int(target_frames[0].shape[1]),
                "height": int(target_frames[0].shape[0]),
                "fps": config["fps"],
                "num_frames": len(target_frames),
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": config["pipeline_version"],
            "commit": producing_commit,
        },
        "optional": optional,
        "identity": {
            "sample_fingerprint": "",
        },
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    try:
        destination = write_sample(
            TaskSample(
                sample_id=candidate.sample_id,
                prompt=config["prompt"],
                input_video=input_path,
                target_video=target_path,
                metadata=metadata,
            ),
            output_root,
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    validate_task_record(
        validate_sample(destination, expected_commit=producing_commit),
        candidate,
        config,
    )
    return destination, {
        "sample_id": candidate.sample_id,
        "status": "generated",
        "risk": optional["risk_content"],
    }


def candidate_record(candidate: Candidate) -> dict[str, Any]:
    return {
        "index": candidate.index,
        "sample_id": candidate.sample_id,
        "sequence": candidate.sequence,
        "source_id": candidate.source_id,
        "start_grid_timestamp_s": round(candidate.points[0].grid_time, 6),
        "end_grid_timestamp_s": round(candidate.points[-1].grid_time, 6),
        "frames": len(candidate.points),
        "archive": {
            key: candidate.archive[key]
            for key in ("key", "bytes", "sha256", "version_id")
        },
    }


def main() -> None:
    args = parse_args()
    task_root = Path(__file__).resolve().parents[2]
    if args.num_samples is not None and args.num_samples < 0:
        raise ValueError("--num-samples must be non-negative")
    config = load_config(args.config)
    producing_commit = clean_producing_commit(task_root, args.pipeline_commit)
    archives = verified_archives(config, args.raw_cache)
    sources = [
        (archive, extracted_sequence(archive, path, args.raw_cache))
        for archive, path in archives
    ]
    candidates = discover_candidates(sources, config)
    if not candidates:
        raise RuntimeError("registered Raw produces zero deterministic candidates")
    selected = (
        candidates if args.num_samples is None else candidates[: args.num_samples]
    )
    report_path = args.report or args.output_root / "task102-run-report.json"
    report = {
        "schema": "task102-generation-report/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "pipeline_version": config["pipeline_version"],
        "producing_commit": producing_commit,
        "config_sha256": hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest(),
        "raw_s3_prefix": config["raw_s3_prefix"],
        "source_inventory": [
            {
                key: archive[key]
                for key in (
                    "sequence",
                    "key",
                    "bytes",
                    "sha256",
                    "version_id",
                )
            }
            for archive, _ in archives
        ],
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "deterministic_order": [
            candidate_record(candidate) for candidate in candidates
        ],
        "output_root": "<runtime-output-root>",
        "destination_s3_uri": args.destination_s3_uri,
        "dry_run": args.dry_run,
        "results": [],
    }
    if not args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        client = s3_client() if args.destination_s3_uri else None
        for candidate in selected:
            sample_dir, result = render_candidate(
                candidate,
                config,
                producing_commit,
                args.output_root,
            )
            validation = validate_sample(
                sample_dir,
                expected_commit=producing_commit,
            )
            validate_task_record(validation, candidate, config)
            result["sample_fingerprint"] = validation["metadata"]["identity"][
                "sample_fingerprint"
            ]
            result["files"] = validation["files"]
            if args.destination_s3_uri:
                result["publication"] = publish_sample(
                    sample_dir,
                    args.destination_s3_uri,
                    s3_client=client,
                )
            report["results"].append(result)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "generated": sum(
                    result["status"] == "generated" for result in report["results"]
                ),
                "skipped": sum(
                    result["status"].startswith("skipped")
                    for result in report["results"]
                ),
                "published": bool(args.destination_s3_uri),
                "report": str(report_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
