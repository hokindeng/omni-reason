"""Deterministic TUM timestamp association and trajectory rendering."""

from __future__ import annotations

import bisect
import io
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config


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
class AssociatedFrame:
    grid_tick: int
    grid_time: float
    rgb: TimedPath
    pose: Pose
    grid_rgb_delta_s: float
    rgb_pose_delta_s: float


@dataclass(frozen=True)
class Candidate:
    source_kind: str
    sequence: str
    run_index: int
    offset: int
    points: tuple[AssociatedFrame, ...]
    right_span_m: float
    forward_span_m: float
    planar_path_m: float

    @property
    def start_timestamp(self) -> float:
        return self.points[0].grid_time

    @property
    def end_timestamp(self) -> float:
        return self.points[-1].grid_time


def parse_timed_paths(text: str) -> list[TimedPath]:
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) < 2:
            raise ValueError("malformed TUM timed-path row")
        rows.append(TimedPath(float(fields[0]), fields[1]))
    return sorted(rows, key=lambda row: row.timestamp)


def parse_poses(text: str) -> list[Pose]:
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) < 8:
            raise ValueError("malformed TUM ground-truth row")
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


def _read_unique_text(archive: tarfile.TarFile, basename: str) -> str:
    matches = [
        member
        for member in archive.getmembers()
        if member.isfile() and Path(member.name).name == basename
    ]
    if len(matches) != 1:
        raise ValueError(f"archive must contain exactly one {basename}")
    handle = archive.extractfile(matches[0])
    if handle is None:
        raise ValueError(f"cannot read {basename}")
    return handle.read().decode("utf-8")


def _relative_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members = {}
    for member in archive.getmembers():
        if not member.isfile() or "/" not in member.name:
            continue
        relative = member.name.split("/", 1)[1]
        if relative in members:
            raise ValueError(f"duplicate archive member: {relative}")
        members[relative] = member
    return members


def _nearest(rows: list, timestamp: float):
    if not rows:
        return None
    times = [row.timestamp for row in rows]
    index = bisect.bisect_left(times, timestamp)
    candidates = [i for i in (index - 1, index) if 0 <= i < len(rows)]
    selected = min(candidates, key=lambda i: (abs(times[i] - timestamp), times[i]))
    return rows[selected], abs(times[selected] - timestamp)


def _rows_within(rows: list[TimedPath], timestamp: float, delta: float):
    times = [row.timestamp for row in rows]
    left = bisect.bisect_left(times, timestamp - delta)
    right = bisect.bisect_right(times, timestamp + delta)
    return rows[left:right]


def associate_frames(
    rgb_rows: list[TimedPath],
    pose_rows: list[Pose],
) -> list[AssociatedFrame]:
    if not rgb_rows or not pose_rows:
        raise ValueError("RGB and pose indexes must be non-empty")
    start = max(rgb_rows[0].timestamp, pose_rows[0].timestamp)
    end = min(rgb_rows[-1].timestamp, pose_rows[-1].timestamp)
    first_rgb_index = bisect.bisect_left(
        [row.timestamp for row in rgb_rows],
        start,
    )
    if first_rgb_index >= len(rgb_rows):
        return []
    origin = rgb_rows[first_rgb_index].timestamp
    grid_count = math.floor((end - origin + 1e-9) / config.GRID_STEP_S) + 1
    used_rgb: set[float] = set()
    points: list[AssociatedFrame] = []
    for grid_tick in range(max(0, grid_count)):
        grid_time = origin + grid_tick * config.GRID_STEP_S
        matches = []
        for rgb in _rows_within(
            rgb_rows,
            grid_time,
            config.MAX_GRID_TO_RGB_DELTA_S,
        ):
            if rgb.timestamp in used_rgb:
                continue
            pose_match = _nearest(pose_rows, rgb.timestamp)
            if pose_match is None:
                continue
            pose, pose_delta = pose_match
            if pose_delta > config.MAX_RGB_TO_POSE_DELTA_S + 1e-12:
                continue
            matches.append(
                (
                    abs(rgb.timestamp - grid_time),
                    pose_delta,
                    rgb.timestamp,
                    rgb,
                    pose,
                )
            )
        if not matches:
            continue
        grid_delta, pose_delta, _, rgb, pose = min(matches)
        used_rgb.add(rgb.timestamp)
        points.append(
            AssociatedFrame(
                grid_tick=grid_tick,
                grid_time=grid_time,
                rgb=rgb,
                pose=pose,
                grid_rgb_delta_s=grid_delta,
                rgb_pose_delta_s=pose_delta,
            )
        )
    return points


def _continuous_runs(points: list[AssociatedFrame]) -> list[list[AssociatedFrame]]:
    runs: list[list[AssociatedFrame]] = []
    for point in points:
        if not runs or point.grid_tick != runs[-1][-1].grid_tick + 1:
            runs.append([point])
        else:
            runs[-1].append(point)
    return runs


def _quaternion_rotation_matrix(
    quaternion_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    """Return the normalized camera-to-world rotation for a TUM pose."""
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise ValueError("pose quaternion has zero norm")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _euler_xyz_quaternion(euler_xyz: np.ndarray) -> tuple[float, float, float, float]:
    """Convert DROID's documented XYZ Euler camera pose to an xyzw quaternion."""
    roll, pitch, yaw = (float(value) / 2.0 for value in euler_xyz)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def local_planar_points(candidate: Candidate | list[AssociatedFrame]) -> np.ndarray:
    """Project translations into first-frame camera right/forward coordinates."""
    points = candidate.points if isinstance(candidate, Candidate) else candidate
    world_xyz = np.asarray([point.pose.xyz for point in points], dtype=np.float64)
    first_rotation = _quaternion_rotation_matrix(points[0].pose.quaternion_xyzw)
    local_xyz = (world_xyz - world_xyz[0]) @ first_rotation
    return local_xyz[:, (0, 2)]


def _planar_motion(
    points: list[AssociatedFrame],
) -> tuple[float, float, float]:
    planar = local_planar_points(points)
    spans = np.ptp(planar, axis=0)
    steps = np.diff(planar, axis=0)
    path = float(np.hypot(steps[:, 0], steps[:, 1]).sum())
    return float(spans[0]), float(spans[1]), path


def discover_candidates(
    archive_path: Path,
    source: config.SourceSpec,
) -> tuple[list[Candidate], dict]:
    with tarfile.open(archive_path, "r:gz") as archive:
        rgb_rows = parse_timed_paths(_read_unique_text(archive, "rgb.txt"))
        pose_rows = parse_poses(_read_unique_text(archive, "groundtruth.txt"))
        members = _relative_members(archive)
    for row in rgb_rows:
        if row.path not in members:
            raise ValueError(f"rgb.txt references a missing member: {row.path}")
    points = associate_frames(rgb_rows, pose_rows)
    candidates = []
    for run_index, run in enumerate(_continuous_runs(points)):
        for offset in range(
            0,
            len(run) - config.FRAMES_PER_WINDOW + 1,
            config.WINDOW_STRIDE_FRAMES,
        ):
            window = run[offset : offset + config.FRAMES_PER_WINDOW]
            right_span, forward_span, planar_path = _planar_motion(window)
            if (
                planar_path < config.MIN_PLANAR_PATH_M
                or max(right_span, forward_span) < config.MIN_PLANAR_SPAN_M
            ):
                continue
            candidates.append(
                Candidate(
                    source_kind="tum-rgbd",
                    sequence=source.sequence,
                    run_index=run_index,
                    offset=offset,
                    points=tuple(window),
                    right_span_m=right_span,
                    forward_span_m=forward_span,
                    planar_path_m=planar_path,
                )
            )
            if len(candidates) >= config.PER_SOURCE_CAP:
                break
        if len(candidates) >= config.PER_SOURCE_CAP:
            break
    return candidates, {
        "source_kind": "tum-rgbd",
        "sequence": source.sequence,
        "source_uri": source.uri,
        "source_version_id": source.version_id,
        "rgb_rows": len(rgb_rows),
        "pose_rows": len(pose_rows),
        "valid_grid_points": len(points),
        "continuous_run_lengths": [len(run) for run in _continuous_runs(points)],
        "candidate_count": len(candidates),
        "max_grid_to_rgb_delta_ms": round(
            max((point.grid_rgb_delta_s for point in points), default=0) * 1000,
            6,
        ),
        "max_rgb_to_pose_delta_ms": round(
            max((point.rgb_pose_delta_s for point in points), default=0) * 1000,
            6,
        ),
    }


def discover_droid_candidates(
    h5_path: Path,
    source: config.DroidSourceSpec,
) -> tuple[list[Candidate], dict]:
    """Derive one high-motion, fixed-scale wrist-camera window per DROID episode."""
    with h5py.File(h5_path, "r") as archive:
        camera_types = archive["observation/camera_type"]
        hand_serials = []
        for serial in sorted(camera_types.keys()):
            values = np.asarray(camera_types[serial][:])
            if values.size and np.all(values == 0):
                hand_serials.append(serial)
        if hand_serials != [source.camera_serial]:
            raise ValueError(
                f"{source.source_id} hand-camera serial differs from frozen roster"
            )
        pose_key = f"observation/camera_extrinsics/{source.camera_serial}_left"
        timestamp_key = (
            "observation/timestamp/cameras/"
            f"{source.camera_serial}_estimated_capture"
        )
        poses = np.asarray(archive[pose_key][:], dtype=np.float64)
        timestamps_ms = np.asarray(archive[timestamp_key][:], dtype=np.int64)
    if poses.ndim != 2 or poses.shape[1] != 6:
        raise ValueError(f"{source.source_id} wrist poses must have shape N x 6")
    usable = min(len(poses), len(timestamps_ms), source.video_frame_count)
    if usable < config.FRAMES_PER_WINDOW:
        return [], {
            "source_kind": "droid-wrist-camera",
            "source_id": source.source_id,
            "lab": source.lab,
            "episode": source.episode,
            "camera_serial": source.camera_serial,
            "pose_rows": len(poses),
            "timestamp_rows": len(timestamps_ms),
            "video_frames": source.video_frame_count,
            "usable_rows": usable,
            "candidate_count": 0,
            "reason": "fewer than one complete window",
        }
    if abs(len(poses) - source.video_frame_count) > 1:
        raise ValueError(
            f"{source.source_id} video/HDF5 row mismatch exceeds one frame"
        )
    if abs(len(timestamps_ms) - source.video_frame_count) > 1:
        raise ValueError(
            f"{source.source_id} video/timestamp row mismatch exceeds one frame"
        )
    if not np.all(np.isfinite(poses[:usable])):
        raise ValueError(f"{source.source_id} contains non-finite wrist poses")
    if np.any(np.diff(timestamps_ms[:usable]) <= 0):
        raise ValueError(f"{source.source_id} camera timestamps are not increasing")

    # DROID camera rows are normally close to 15 Hz, while Task 100's media
    # contract is 10 FPS. Associate source rows to a 0.1-second grid so output
    # playback duration and the metric trajectory timeline remain aligned.
    source_times_ms = timestamps_ms[:usable]
    origin_ms = int(source_times_ms[0])
    end_ms = int(source_times_ms[-1])
    grid_count = math.floor(
        ((end_ms - origin_ms) / 1000.0 + 1e-9) / config.GRID_STEP_S
    ) + 1
    points = []
    used_indices: set[int] = set()
    for grid_tick in range(max(0, grid_count)):
        target_ms = origin_ms + grid_tick * config.GRID_STEP_S * 1000.0
        insertion = int(np.searchsorted(source_times_ms, target_ms, side="left"))
        row_candidates = [
            index
            for index in (insertion - 1, insertion)
            if 0 <= index < usable and index not in used_indices
        ]
        if not row_candidates:
            continue
        index = min(
            row_candidates,
            key=lambda value: (
                abs(float(source_times_ms[value]) - target_ms),
                int(source_times_ms[value]),
            ),
        )
        grid_delta_s = abs(float(source_times_ms[index]) - target_ms) / 1000.0
        if grid_delta_s > config.MAX_GRID_TO_RGB_DELTA_S + 1e-12:
            continue
        used_indices.add(index)
        source_timestamp = float((int(source_times_ms[index]) - origin_ms) / 1000.0)
        pose = Pose(
            timestamp=source_timestamp,
            xyz=tuple(float(value) for value in poses[index, :3]),
            quaternion_xyzw=_euler_xyz_quaternion(poses[index, 3:6]),
        )
        points.append(
            AssociatedFrame(
                grid_tick=grid_tick,
                grid_time=grid_tick * config.GRID_STEP_S,
                rgb=TimedPath(
                    timestamp=source_timestamp,
                    path=f"frame/{index:09d}",
                ),
                pose=pose,
                grid_rgb_delta_s=grid_delta_s,
                rgb_pose_delta_s=0.0,
            )
        )

    eligible = []
    rejected = {"low_motion": 0, "fixed_scale_overflow": 0}
    runs = _continuous_runs(points)
    window_count = 0
    for run_index, run in enumerate(runs):
        for run_offset in range(
            0,
            len(run) - config.FRAMES_PER_WINDOW + 1,
            config.WINDOW_STRIDE_FRAMES,
        ):
            window_count += 1
            window = run[run_offset : run_offset + config.FRAMES_PER_WINDOW]
            right_span, forward_span, planar_path = _planar_motion(window)
            if (
                planar_path < config.MIN_PLANAR_PATH_M
                or max(right_span, forward_span) < config.MIN_PLANAR_SPAN_M
            ):
                rejected["low_motion"] += 1
                continue
            source_row_start = int(window[0].rgb.path.rsplit("/", 1)[1])
            candidate = Candidate(
                source_kind="droid-wrist-camera",
                sequence=source.source_id,
                run_index=run_index,
                offset=source_row_start,
                points=tuple(window),
                right_span_m=right_span,
                forward_span_m=forward_span,
                planar_path_m=planar_path,
            )
            try:
                trajectory_render_geometry(candidate)
            except ValueError:
                rejected["fixed_scale_overflow"] += 1
                continue
            eligible.append(candidate)
    eligible.sort(key=lambda item: (-item.planar_path_m, item.offset))
    selected = eligible[:1]
    return selected, {
        "source_kind": "droid-wrist-camera",
        "source_id": source.source_id,
        "lab": source.lab,
        "episode": source.episode,
        "camera_serial": source.camera_serial,
        "h5_uri": source.h5.uri,
        "h5_version_id": source.h5.version_id,
        "video_uri": source.video.uri,
        "video_version_id": source.video.version_id,
        "pose_rows": len(poses),
        "timestamp_rows": len(timestamps_ms),
        "video_frames": source.video_frame_count,
        "usable_rows": usable,
        "source_median_period_ms": round(
            float(np.median(np.diff(source_times_ms))),
            6,
        ),
        "resampled_grid_points": len(points),
        "continuous_run_lengths": [len(run) for run in runs],
        "max_grid_to_source_delta_ms": round(
            max((point.grid_rgb_delta_s for point in points), default=0) * 1000,
            6,
        ),
        "window_count": window_count,
        "rejected_windows": rejected,
        "candidate_count": len(selected),
        "selected_offset": selected[0].offset if selected else None,
    }


def read_candidate_rgb_frames(
    archive_path: Path,
    candidates: list[Candidate],
) -> dict[tuple[str, str], np.ndarray]:
    if not candidates:
        return {}
    sequences = {candidate.sequence for candidate in candidates}
    if len(sequences) != 1:
        raise ValueError("one archive read may contain candidates from only one sequence")
    sequence = next(iter(sequences))
    paths = {
        point.rgb.path
        for candidate in candidates
        for point in candidate.points
    }
    frames = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        members = _relative_members(archive)
        ordered = sorted((members[path] for path in paths), key=lambda item: item.offset_data)
        for member in ordered:
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"cannot read archive member: {member.name}")
            relative = member.name.split("/", 1)[1]
            image = Image.open(io.BytesIO(handle.read())).convert("RGB")
            if image.size != (config.WIDTH, config.HEIGHT):
                raise ValueError(
                    f"{relative} has unexpected size {image.size}; expected "
                    f"{config.WIDTH}x{config.HEIGHT}"
                )
            frames[(sequence, relative)] = transform_input_frame(
                np.asarray(image, dtype=np.uint8)
            )
    if {path for source_sequence, path in frames if source_sequence == sequence} != paths:
        raise ValueError("not every selected RGB frame was decoded")
    return frames


def transform_input_frame(frame: np.ndarray) -> np.ndarray:
    if frame.shape != (config.HEIGHT, config.WIDTH, 3):
        raise ValueError(f"unexpected RGB frame shape: {frame.shape}")
    cropped = frame[config.INPUT_CROP_TOP_PX :, :, :]
    canvas = np.full(
        (config.HEIGHT, config.WIDTH, 3),
        config.CANVAS_RGB,
        dtype=np.uint8,
    )
    start = config.INPUT_LETTERBOX_TOP_PX
    canvas[start : start + config.INPUT_CONTENT_HEIGHT, :, :] = cropped
    return canvas


def droid_input_geometry(source_width: int, source_height: int) -> dict:
    if source_width < 1 or source_height < 1:
        raise ValueError("DROID source geometry must be positive")
    scale = min(
        config.DROID_INPUT_WIDTH / source_width,
        config.DROID_INPUT_HEIGHT / source_height,
    )
    resized_width = min(
        config.DROID_INPUT_WIDTH,
        max(1, int(round(source_width * scale))),
    )
    resized_height = min(
        config.DROID_INPUT_HEIGHT,
        max(1, int(round(source_height * scale))),
    )
    return {
        "source_width_px": source_width,
        "source_height_px": source_height,
        "resize_width_px": resized_width,
        "resize_height_px": resized_height,
        "letterbox_left_px": (config.WIDTH - resized_width) // 2,
        "letterbox_top_px": (config.HEIGHT - resized_height) // 2,
    }


def transform_droid_input_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"unexpected DROID RGB frame shape: {frame.shape}")
    geometry = droid_input_geometry(frame.shape[1], frame.shape[0])
    image = Image.fromarray(frame.astype(np.uint8), mode="RGB")
    image = image.resize(
        (geometry["resize_width_px"], geometry["resize_height_px"]),
        Image.Resampling.LANCZOS,
    )
    canvas = np.full(
        (config.HEIGHT, config.WIDTH, 3),
        config.CANVAS_RGB,
        dtype=np.uint8,
    )
    top = geometry["letterbox_top_px"]
    left = geometry["letterbox_left_px"]
    canvas[
        top : top + geometry["resize_height_px"],
        left : left + geometry["resize_width_px"],
        :,
    ] = np.asarray(image)
    return canvas


def read_droid_candidate_rgb_frames(
    video_path: Path,
    candidate: Candidate,
) -> dict[tuple[str, str], np.ndarray]:
    import imageio.v2 as imageio

    requested = {
        int(point.rgb.path.rsplit("/", 1)[1])
        for point in candidate.points
    }
    frames = {}
    reader = imageio.get_reader(video_path)
    try:
        for index in sorted(requested):
            frame = np.asarray(reader.get_data(index), dtype=np.uint8)
            frames[(candidate.sequence, f"frame/{index:09d}")] = (
                transform_droid_input_frame(frame)
            )
    finally:
        reader.close()
    if len(frames) != len(requested):
        raise ValueError(f"{candidate.sequence} did not decode every selected frame")
    return frames


def trajectory_render_geometry(candidate: Candidate):
    planar = local_planar_points(candidate)
    low = planar.min(axis=0)
    high = planar.max(axis=0)
    span = high - low
    scale = config.TARGET_PIXELS_PER_METRE
    available = np.asarray(
        [config.WIDTH, config.HEIGHT],
        dtype=np.float64,
    ) - 2 * config.CANVAS_PADDING_PX
    rendered_span = span * scale
    if np.any(rendered_span > available + 1e-9):
        raise ValueError(
            "candidate trajectory does not fit the fixed task-wide target scale"
        )
    centre = (low + high) / 2
    all_pixels = np.empty_like(planar)
    all_pixels[:, 0] = (planar[:, 0] - centre[0]) * scale + config.WIDTH / 2
    all_pixels[:, 1] = config.HEIGHT / 2 - (planar[:, 1] - centre[1]) * scale
    margins = (
        np.asarray([config.WIDTH, config.HEIGHT], dtype=np.float64)
        - rendered_span
    ) / 2
    return planar, low, high, all_pixels, margins


def render_target_frames(candidate: Candidate):
    planar, _, _, all_pixels, _ = trajectory_render_geometry(candidate)
    start_x, start_y = (float(value) for value in all_pixels[0])
    label_font = ImageFont.load_default(size=config.LABEL_FONT_SIZE_PX)
    for index in range(len(candidate.points)):
        canvas = Image.new(
            "RGB",
            (config.WIDTH, config.HEIGHT),
            config.CANVAS_RGB,
        )
        draw = ImageDraw.Draw(canvas)
        draw.line(
            [(config.CANVAS_PADDING_PX, start_y), (config.WIDTH - config.CANVAS_PADDING_PX, start_y)],
            fill=config.AXIS_RGB,
            width=1,
        )
        draw.line(
            [(start_x, config.CANVAS_PADDING_PX), (start_x, config.HEIGHT - config.CANVAS_PADDING_PX)],
            fill=config.AXIS_RGB,
            width=1,
        )
        draw.text(
            (12, 8),
            "LOCAL CAMERA PLANE",
            fill=config.TEXT_RGB,
            font=label_font,
        )
        draw.text(
            (config.WIDTH - 78, 8),
            "RIGHT +",
            fill=config.TEXT_RGB,
            font=label_font,
        )
        draw.text(
            (12, 27),
            "FORWARD +",
            fill=config.TEXT_RGB,
            font=label_font,
        )
        draw.text(
            (config.WIDTH - 118, 27),
            "400 px/m",
            fill=config.TEXT_RGB,
            font=label_font,
        )
        path = [
            (float(x), float(y))
            for x, y in all_pixels[: index + 1]
        ]
        if len(path) > 1:
            draw.line(
                path,
                fill=config.PATH_RGB,
                width=config.PATH_WIDTH_PX,
                joint="curve",
            )
        draw.ellipse(
            (start_x - 4, start_y - 4, start_x + 4, start_y + 4),
            outline=config.START_RGB,
            width=2,
        )
        current_x, current_y = path[-1]
        radius = config.MARKER_RADIUS_PX
        draw.ellipse(
            (
                current_x - radius,
                current_y - radius,
                current_x + radius,
                current_y + radius,
            ),
            fill=config.MARKER_RGB,
        )
        right_m, forward_m = planar[index]
        draw.text(
            (12, config.HEIGHT - 24),
            (
                f"RIGHT {right_m:+.2f} m   FORWARD {forward_m:+.2f} m   "
                f"FRAME {index + 1:02d}/{len(candidate.points):02d}"
            ),
            fill=config.TEXT_RGB,
            font=label_font,
        )
        yield np.asarray(canvas, dtype=np.uint8)


def render_facts(candidate: Candidate) -> dict:
    _, low, high, _, margins = trajectory_render_geometry(candidate)
    return {
        "coordinate_frame": "first-frame-camera-right-forward",
        "planar_bounds_m": {
            "min_right": round(float(low[0]), 7),
            "max_right": round(float(high[0]), 7),
            "min_forward": round(float(low[1]), 7),
            "max_forward": round(float(high[1]), 7),
        },
        "scale_policy": "fixed-task-wide",
        "pixels_per_metre": config.TARGET_PIXELS_PER_METRE,
        "minimum_margin_px": round(float(margins.min()), 7),
    }
