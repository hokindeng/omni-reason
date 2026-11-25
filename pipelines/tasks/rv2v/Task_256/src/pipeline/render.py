"""Static scene-map construction and lossless lane-topology video rendering."""

from __future__ import annotations

import colorsys
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow.feather as feather
from PIL import Image

from .catalog import Candidate
from .config import DEFAULT_CONFIG, PipelineConfig
from .geometry import (
    Pose,
    clip_polyline_to_roi,
    ego_to_camera,
    interpolate_pose,
    project_camera_polyline,
)


@dataclass(frozen=True)
class LaneInstance:
    lane_id: str
    centerline_city: np.ndarray
    source_timestamp_ns: int
    source_arc_length_m: float


@dataclass(frozen=True)
class SceneMap:
    lanes: dict[str, LaneInstance]
    topology_edges: tuple[tuple[str, str], ...]
    intrinsic: dict[str, object]
    extrinsic: dict[str, object]
    colors_rgb: dict[str, tuple[int, int, int]]
    annotation_timestamps_ns: tuple[int, ...]


@dataclass(frozen=True)
class PoseTable:
    timestamps_ns: np.ndarray
    quaternions_wxyz: np.ndarray
    translations_m: np.ndarray


@dataclass(frozen=True)
class RenderStats:
    frame_timestamps_ns: tuple[int, ...]
    lane_count: int
    topology_edge_count: int
    overlay_pixel_counts: tuple[int, ...]
    pose_exact_count: int
    pose_interpolated_count: int
    maximum_pose_bracket_ns: int
    input_frame_manifest_sha256: str

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "frame_count": len(self.frame_timestamps_ns),
            "first_timestamp_ns": self.frame_timestamps_ns[0],
            "last_timestamp_ns": self.frame_timestamps_ns[-1],
            "lane_instance_count": self.lane_count,
            "topology_edge_count": self.topology_edge_count,
            "overlay_pixels": {
                "minimum": min(self.overlay_pixel_counts),
                "median": int(np.median(self.overlay_pixel_counts)),
                "maximum": max(self.overlay_pixel_counts),
                "per_frame": list(self.overlay_pixel_counts),
            },
            "pose_lookup": {
                "exact_count": self.pose_exact_count,
                "interpolated_count": self.pose_interpolated_count,
                "maximum_interpolation_bracket_ns": self.maximum_pose_bracket_ns,
                "fallback": "linear-translation+slerp-rotation",
            },
            "input_frame_manifest_sha256": self.input_frame_manifest_sha256,
        }


def _arc_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def scene_palette(lane_ids: list[str], scene_key: str) -> dict[str, tuple[int, int, int]]:
    """Scene-wide, deterministic, collision-free palette keyed by stable lane ID."""
    ordered = sorted(set(lane_ids), key=lambda value: (len(value), value))
    if not ordered:
        return {}
    offset = int(hashlib.sha256(scene_key.encode("utf-8")).hexdigest()[:8], 16) / 2**32
    result: dict[str, tuple[int, int, int]] = {}
    used: set[tuple[int, int, int]] = set()
    golden = 0.6180339887498949
    for index, lane_id in enumerate(ordered):
        hue = (offset + index * golden) % 1.0
        color = tuple(int(round(channel * 255)) for channel in colorsys.hsv_to_rgb(hue, 0.92, 1.0))
        if color in used:
            for shift in range(1, 256):
                candidate = ((color[0] + shift) % 256, color[1], color[2])
                if candidate not in used:
                    color = candidate
                    break
            else:
                raise ValueError("cannot allocate unique lane colors")
        used.add(color)
        result[lane_id] = color
    return result


def load_scene_map(
    candidate: Candidate,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SceneMap:
    selected: dict[str, LaneInstance] = {}
    edges: set[tuple[str, str]] = set()
    intrinsic: dict[str, object] | None = None
    extrinsic: dict[str, object] | None = None
    timestamps: list[int] = []
    for path in candidate.annotation_files:
        document = json.loads(path.read_text(encoding="utf-8"))
        timestamp = int(document["timestamp"])
        timestamps.append(timestamp)
        pose = Pose(
            np.asarray(document["pose"]["rotation"], dtype=np.float64),
            np.asarray(document["pose"]["translation"], dtype=np.float64),
        )
        camera = document["sensor"][config.camera_name]
        if intrinsic is None:
            intrinsic = camera["intrinsic"]
            extrinsic = camera["extrinsic"]
        annotation = document["annotation"]
        lanes = annotation["lane_segment"]
        ids = [str(lane["id"]) for lane in lanes]
        for lane in lanes:
            lane_id = str(lane["id"])
            points_city = pose.ego_to_city(np.asarray(lane["centerline"], dtype=np.float64))
            length = _arc_length(points_city)
            observed = LaneInstance(lane_id, points_city, timestamp, length)
            previous = selected.get(lane_id)
            if previous is None or (length, -timestamp) > (
                previous.source_arc_length_m,
                -previous.source_timestamp_ns,
            ):
                selected[lane_id] = observed
        for i, row in enumerate(annotation["topology_lsls"]):
            for j, value in enumerate(row):
                if int(value):
                    edges.add((ids[i], ids[j]))
    if intrinsic is None or extrinsic is None or not selected:
        raise ValueError("scene has no renderable lane map")
    invalid_edges = sorted(edge for edge in edges if edge[0] not in selected or edge[1] not in selected)
    if invalid_edges:
        raise ValueError(f"topology references unknown lane IDs: {invalid_edges[:3]}")
    return SceneMap(
        lanes=selected,
        topology_edges=tuple(sorted(edges)),
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        colors_rgb=scene_palette(list(selected), candidate.av2_log_id),
        annotation_timestamps_ns=tuple(timestamps),
    )


def load_pose_table(path: str | Path) -> PoseTable:
    table = feather.read_table(
        path,
        columns=["timestamp_ns", "qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"],
    )
    columns = {name: np.asarray(table[name].to_numpy()) for name in table.column_names}
    return PoseTable(
        timestamps_ns=columns["timestamp_ns"].astype(np.int64),
        quaternions_wxyz=np.column_stack(
            [columns["qw"], columns["qx"], columns["qy"], columns["qz"]]
        ).astype(np.float64),
        translations_m=np.column_stack(
            [columns["tx_m"], columns["ty_m"], columns["tz_m"]]
        ).astype(np.float64),
    )


def _draw_projected_segments(
    image: np.ndarray,
    mask: np.ndarray,
    segments: tuple[tuple[tuple[int, int], tuple[int, int]], ...],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    for first, second in segments:
        cv2.line(image, first, second, color, thickness, lineType=cv2.LINE_AA)
        cv2.line(mask, first, second, 255, thickness, lineType=cv2.LINE_AA)


def _arrow_points(scene: SceneMap, source: str, successor: str, config: PipelineConfig) -> np.ndarray:
    start = scene.lanes[source].centerline_city[-1]
    successor_points = scene.lanes[successor].centerline_city
    direction = successor_points[0] - start
    if np.linalg.norm(direction) < config.coincident_endpoint_threshold_m:
        direction = successor_points[1] - successor_points[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        source_points = scene.lanes[source].centerline_city
        direction = source_points[-1] - source_points[-2]
        norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError(f"degenerate topology arrow {source}->{successor}")
    return np.vstack([start, start + direction / norm * config.arrow_length_m])


def render_overlay_frame(
    source_rgb: np.ndarray,
    *,
    scene: SceneMap,
    ego_pose: Pose,
    intrinsic_scale: tuple[float, float] = (1.0, 1.0),
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    if source_rgb.ndim != 3 or source_rgb.shape[2] != 3 or source_rgb.dtype != np.uint8:
        raise ValueError("source image must be uint8 RGB")
    height, width = source_rgb.shape[:2]
    target = source_rgb.copy()
    mask = np.zeros((height, width), dtype=np.uint8)
    scaled_k = np.asarray(scene.intrinsic["K"], dtype=np.float64).copy()
    scaled_k[0, :] *= intrinsic_scale[0]
    scaled_k[1, :] *= intrinsic_scale[1]
    scaled_intrinsic = {**scene.intrinsic, "K": scaled_k}
    for lane_id in sorted(scene.lanes, key=lambda value: (len(value), value)):
        lane = scene.lanes[lane_id]
        points_ego = ego_pose.city_to_ego(lane.centerline_city)
        for piece in clip_polyline_to_roi(points_ego, config=config):
            points_camera = ego_to_camera(piece, scene.extrinsic)
            segments = project_camera_polyline(
                points_camera,
                scaled_intrinsic,
                width=width,
                height=height,
                config=config,
            )
            _draw_projected_segments(
                target,
                mask,
                segments,
                scene.colors_rgb[lane_id],
                config.centerline_thickness_px,
            )
    for source, successor in scene.topology_edges:
        points_city = _arrow_points(scene, source, successor, config)
        points_ego = ego_pose.city_to_ego(points_city)
        pieces = clip_polyline_to_roi(points_ego, config=config)
        if not pieces:
            continue
        segments = project_camera_polyline(
            ego_to_camera(pieces[0], scene.extrinsic),
            scaled_intrinsic,
            width=width,
            height=height,
            config=config,
        )
        if not segments:
            continue
        first, second = segments[-1]
        color = scene.colors_rgb[source]
        cv2.arrowedLine(
            target,
            first,
            second,
            color,
            config.arrow_thickness_px,
            line_type=cv2.LINE_AA,
            tipLength=config.arrow_tip_length_fraction,
        )
        cv2.arrowedLine(
            mask,
            first,
            second,
            255,
            config.arrow_thickness_px,
            line_type=cv2.LINE_AA,
            tipLength=config.arrow_tip_length_fraction,
        )
    if not np.array_equal(target[mask == 0], source_rgb[mask == 0]):
        raise AssertionError("renderer modified pixels outside its overlay mask")
    return target, mask


def _video_writer(path: Path, codec: str, config: PipelineConfig):
    return imageio.get_writer(
        path,
        format="FFMPEG",
        mode="I",
        fps=config.output_fps,
        codec=codec,
        pixelformat=config.writer_pixel_format,
        macro_block_size=None,
        output_params=[
            "-vf",
            f"scale=out_color_matrix={config.video_color_space}:out_range=tv",
            "-crf",
            str(config.video_crf),
            "-preset",
            config.video_preset,
            "-threads",
            str(config.video_threads),
            "-color_range",
            config.video_color_range,
            "-colorspace",
            config.video_color_space,
            "-color_trc",
            config.video_color_transfer,
            "-color_primaries",
            config.video_color_primaries,
            "-x264-params",
            (
                f"colorprim={config.video_color_primaries}:"
                f"transfer={config.video_color_transfer}:"
                f"colormatrix={config.video_color_space}:fullrange=off"
            ),
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
        ffmpeg_log_level="error",
    )


def load_input_frame(
    frame_path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Decode the official JPEG and apply the frozen Input/Target resize once."""
    with Image.open(frame_path) as image:
        rgb = image.convert("RGB")
        native_width, native_height = rgb.size
        if (native_width, native_height) != (config.output_width, config.output_height):
            rgb = rgb.resize(
                (config.output_width, config.output_height),
                resample=Image.Resampling.LANCZOS,
            )
        source = np.asarray(rgb, dtype=np.uint8).copy()
    return source, (
        config.output_width / native_width,
        config.output_height / native_height,
    )


def render_candidate(
    candidate: Candidate,
    output_directory: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> RenderStats:
    config.validate()
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    scene = load_scene_map(candidate, config=config)
    poses = load_pose_table(candidate.pose_path)
    frames = candidate.frames
    input_writer = _video_writer(
        output / "input_video.mp4", config.input_video_codec, config
    )
    target_writer = _video_writer(
        output / "target_video.mp4", config.target_video_codec, config
    )
    exact_count = 0
    interpolated_count = 0
    max_bracket = 0
    overlay_counts: list[int] = []
    frame_digest = hashlib.sha256()
    timestamps: list[int] = []
    try:
        for frame_path in frames:
            timestamp = int(frame_path.stem)
            timestamps.append(timestamp)
            pose, method, bracket = interpolate_pose(
                timestamp,
                poses.timestamps_ns,
                poses.quaternions_wxyz,
                poses.translations_m,
                config=config,
            )
            if method == "exact":
                exact_count += 1
            else:
                interpolated_count += 1
            max_bracket = max(max_bracket, bracket)
            source, intrinsic_scale = load_input_frame(frame_path, config=config)
            target, mask = render_overlay_frame(
                source,
                scene=scene,
                ego_pose=pose,
                intrinsic_scale=intrinsic_scale,
                config=config,
            )
            input_writer.append_data(source)
            target_writer.append_data(target)
            overlay_counts.append(int(np.count_nonzero(mask)))
            frame_digest.update(str(timestamp).encode("ascii"))
            frame_digest.update(b"\0")
            frame_digest.update(hashlib.sha256(frame_path.read_bytes()).digest())
    finally:
        input_writer.close()
        target_writer.close()
    if len(timestamps) != len(frames) or not any(overlay_counts):
        raise ValueError("candidate produced no visible lane overlay")
    return RenderStats(
        frame_timestamps_ns=tuple(timestamps),
        lane_count=len(scene.lanes),
        topology_edge_count=len(scene.topology_edges),
        overlay_pixel_counts=tuple(overlay_counts),
        pose_exact_count=exact_count,
        pose_interpolated_count=interpolated_count,
        maximum_pose_bracket_ns=max_bracket,
        input_frame_manifest_sha256=frame_digest.hexdigest(),
    )
