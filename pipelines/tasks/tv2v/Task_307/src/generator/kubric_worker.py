"""Pinned Kubric/Blender scene renderer and TAP-Vid GT point extractor."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import config


def _load_tapvid_dataset_module():
    kubric_root = Path(os.environ.get("TASK307_KUBRIC_ROOT", "/opt/kubric"))
    source = kubric_root / "challenges" / "point_tracking" / "dataset.py"
    if not source.is_file():
        raise RuntimeError(f"pinned Kubric TAP-Vid point code is missing: {source}")
    spec = importlib.util.spec_from_file_location("task307_tapvid_dataset", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import the pinned Kubric TAP-Vid point code")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _quat_z(angle: float) -> tuple[float, float, float, float]:
    return math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)


def _insert_per_frame_motion(
    asset: Any,
    *,
    start_position: tuple[float, float, float],
    end_position: tuple[float, float, float],
    start_quaternion: tuple[float, float, float, float] | None = None,
    end_quaternion: tuple[float, float, float, float] | None = None,
) -> None:
    """Bind Kubric state and Blender integer-frame transforms to identical values."""
    if (start_quaternion is None) != (end_quaternion is None):
        raise ValueError("quaternion endpoints must be supplied together")
    for frame_index in range(config.NUM_FRAMES):
        alpha = frame_index / (config.NUM_FRAMES - 1)
        asset.position = tuple(
            (1.0 - alpha) * start + alpha * end
            for start, end in zip(start_position, end_position)
        )
        asset.keyframe_insert("position", frame_index)
        if start_quaternion is not None and end_quaternion is not None:
            quaternion = (
                np.asarray(start_quaternion) * (1.0 - alpha)
                + np.asarray(end_quaternion) * alpha
            )
            quaternion /= np.linalg.norm(quaternion)
            asset.quaternion = tuple(float(value) for value in quaternion)
            asset.keyframe_insert("quaternion", frame_index)


def _uint8_rgb(value: np.ndarray) -> np.ndarray:
    rgb = np.asarray(value)[..., :3]
    if np.issubdtype(rgb.dtype, np.floating):
        rgb = np.clip(np.rint(rgb * 255.0), 0, 255)
    return rgb.astype(np.uint8)


def _normal_float(value: np.ndarray) -> np.ndarray:
    normal = np.asarray(value, dtype=np.float32)
    if float(np.max(normal)) > 2.0:
        normal = normal / 65535.0 * 2.0 - 1.0
    return normal


def _local_coordinate(value: np.ndarray) -> np.ndarray:
    coordinate = np.asarray(value, dtype=np.float32)
    if float(np.max(coordinate)) > 2.0:
        coordinate = coordinate / 65535.0 - 0.5
    return coordinate


def _has_reappearance(occluded: np.ndarray) -> bool:
    after_query = np.flatnonzero(occluded[config.QUERY_FRAMES :])
    if not len(after_query):
        return False
    first = int(after_query[0] + config.QUERY_FRAMES)
    return bool(np.any(~occluded[first + 1 :]))


def _is_separated_from_selected(
    candidate: dict[str, Any], selected: list[dict[str, Any]]
) -> bool:
    """Keep every simultaneously drawn identity independently readable."""
    candidate_centers = np.floor(
        np.asarray(candidate["positions"], dtype=np.float32) + 0.5
    )
    for existing in selected:
        existing_centers = np.floor(
            np.asarray(existing["positions"], dtype=np.float32) + 0.5
        )
        distances = np.linalg.norm(candidate_centers - existing_centers, axis=1)
        if np.any(distances < config.MIN_MARKER_CENTER_SEPARATION):
            return False
    return True


def _query_candidates(
    segmentation: np.ndarray, eligible_ids: set[int], seed: int
) -> list[tuple[int, int, int]]:
    offset = seed % config.GRID_STRIDE
    candidates: list[tuple[int, int, int]] = []
    for y in range(
        config.GRID_MARGIN + offset,
        config.HEIGHT - config.GRID_MARGIN,
        config.GRID_STRIDE,
    ):
        for x in range(
            config.GRID_MARGIN + offset,
            config.WIDTH - config.GRID_MARGIN,
            config.GRID_STRIDE,
        ):
            segment_id = int(segmentation[y, x])
            if segment_id not in eligible_ids:
                continue
            patch = segmentation[y - 2 : y + 3, x - 2 : x + 3]
            if patch.shape != (5, 5) or not np.all(patch == segment_id):
                continue
            candidates.append((segment_id, y, x))
    return candidates


def _extract_tracks(
    *,
    data_stack: dict[str, np.ndarray],
    scene: Any,
    visible_assets: list[Any],
    seed: int,
) -> list[dict[str, Any]]:
    tapvid = _load_tapvid_dataset_module()

    segmentation = np.asarray(data_stack["segmentation"])[..., 0].astype(np.int32)
    object_coordinates = np.asarray(data_stack["object_coordinates"])
    normals = _normal_float(np.asarray(data_stack["normal"]))
    depth = np.asarray(data_stack["depth"], dtype=np.float32)
    eligible_ids = {
        index + 1
        for index, asset in enumerate(visible_assets)
        if bool(asset.metadata.get("query_eligible", False))
    }
    raw_candidates = _query_candidates(segmentation[0], eligible_ids, seed)
    if len(raw_candidates) < config.NUM_QUERY_POINTS:
        raise RuntimeError("insufficient first-frame eroded-grid query points")

    camera_info = scene.camera
    cam_positions = camera_info.get_values_over_time("position")
    cam_quaternions = camera_info.get_values_over_time("quaternion")
    intrinsics, matrix_world = tapvid.get_camera_matrices(
        camera_info.focal_length,
        cam_positions,
        cam_quaternions,
        camera_info.sensor_width,
        [config.HEIGHT, config.WIDTH],
        num_frames=config.NUM_FRAMES,
    )
    camera = {"intrinsics": intrinsics, "matrix_world": matrix_world}
    instance_info = __import__("kubric").get_instance_info(
        scene, assets_subset=visible_assets
    )
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for segment_id, y, x in raw_candidates:
        grouped[segment_id].append((y, x))

    extracted: list[dict[str, Any]] = []
    for segment_id in sorted(grouped):
        pixels = grouped[segment_id]
        object_index = segment_id - 1
        info = instance_info[object_index]
        points = np.stack(
            [_local_coordinate(object_coordinates[0, y, x]) for y, x in pixels], axis=0
        )
        point_normals = np.stack([normals[0, y, x] for y, x in pixels], axis=0)
        reprojection = tapvid.single_object_reproject(
            bbox_3d=np.asarray(info["bboxes_3d"], dtype=np.float32),
            pt=points,
            pt_segments=segment_id,
            camera=camera,
            cam_positions=np.asarray(cam_positions, dtype=np.float32),
            num_frames=config.NUM_FRAMES,
            depth_map=depth,
            segments=np.asarray(data_stack["segmentation"], dtype=np.int32),
            window=np.asarray([0, 0, config.HEIGHT, config.WIDTH], dtype=np.float32),
            input_size=[config.HEIGHT, config.WIDTH],
            quat=np.asarray(info["quaternions"], dtype=np.float32),
            normals=point_normals,
            frame_for_pt=np.zeros(len(pixels), dtype=np.int32),
            trust_normals=np.ones((len(pixels), 1), dtype=bool),
        )
        positions, occluded = reprojection[:2]
        positions_np = np.asarray(positions.numpy(), dtype=np.float32)
        occluded_np = np.asarray(occluded.numpy(), dtype=bool)
        for pixel, trajectory, visibility in zip(pixels, positions_np, occluded_np):
            if np.any(visibility[: config.QUERY_FRAMES]):
                continue
            if not np.all(np.isfinite(trajectory)):
                continue
            if not (
                np.all(trajectory[:, 0] >= config.HOLLOW_RADIUS)
                and np.all(trajectory[:, 0] < config.WIDTH - config.HOLLOW_RADIUS)
                and np.all(trajectory[:, 1] >= config.HOLLOW_RADIUS)
                and np.all(trajectory[:, 1] < config.HEIGHT - config.HOLLOW_RADIUS)
            ):
                continue
            displacement = float(np.linalg.norm(trajectory[-1] - trajectory[0]))
            if displacement < 8.0:
                continue
            extracted.append(
                {
                    "object_name": visible_assets[object_index].name,
                    "object_segmentation_id": segment_id,
                    "query_pixel": [int(pixel[1]), int(pixel[0])],
                    "positions": trajectory,
                    "occluded": visibility,
                    "reappears": _has_reappearance(visibility),
                }
            )

    by_object: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for track in extracted:
        by_object[int(track["object_segmentation_id"])].append(track)
    ordered_by_object: dict[int, list[dict[str, Any]]] = {}
    for segment_id in sorted(by_object):
        ordered_by_object[segment_id] = sorted(
            by_object[segment_id],
            key=lambda item: (
                not bool(item["reappears"]),
                item["query_pixel"][1],
                item["query_pixel"][0],
            ),
        )
    selected: list[dict[str, Any]] = []
    selected_identities: set[int] = set()
    for _ in range(2):
        for segment_id in sorted(ordered_by_object):
            choice = next(
                (
                    item
                    for item in ordered_by_object[segment_id]
                    if id(item) not in selected_identities
                    and _is_separated_from_selected(item, selected)
                ),
                None,
            )
            if choice is not None:
                selected.append(choice)
                selected_identities.add(id(choice))
    if len(selected) < config.NUM_QUERY_POINTS:
        remaining = [item for item in extracted if id(item) not in selected_identities]
        remaining.sort(
            key=lambda item: (
                not bool(item["reappears"]),
                int(item["object_segmentation_id"]),
                item["query_pixel"][1],
                item["query_pixel"][0],
            )
        )
        for item in remaining:
            if _is_separated_from_selected(item, selected):
                selected.append(item)
                selected_identities.add(id(item))
            if len(selected) == config.NUM_QUERY_POINTS:
                break
    selected = selected[: config.NUM_QUERY_POINTS]
    if len(selected) != config.NUM_QUERY_POINTS:
        raise RuntimeError(
            "deterministic selection did not produce exactly eight tracks"
        )
    if (
        sum(bool(item["reappears"]) for item in selected)
        < config.REQUIRED_REAPPEARING_TRACKS
    ):
        raise RuntimeError(
            "scene lacks the required visible-occluded-reappearing track coverage"
        )

    result: list[dict[str, Any]] = []
    for point_id, item in enumerate(selected):
        trajectory = np.floor(
            np.asarray(item["positions"], dtype=np.float32) + 0.5
        ).astype(np.int32)
        result.append(
            {
                "point_id": point_id,
                "object_name": item["object_name"],
                "object_segmentation_id": int(item["object_segmentation_id"]),
                "query_xy": [int(value) for value in trajectory[0]],
                "positions_xy": [
                    [int(value) for value in position] for position in trajectory
                ],
                "occluded": [bool(value) for value in item["occluded"]],
            }
        )
    return result


def generate_scene_bundle(output_root: str | Path, *, candidate_index: int) -> None:
    import kubric as kb
    from kubric.renderer import Blender

    seed = config.candidate_seed(candidate_index)
    rng = np.random.RandomState(seed)
    output_root = Path(output_root)
    rgb_root = output_root / "rgb"
    rgb_root.mkdir(parents=True, exist_ok=False)
    scratch_root = output_root / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=False)

    scene = kb.Scene(
        resolution=(config.WIDTH, config.HEIGHT),
        frame_start=0,
        frame_end=config.NUM_FRAMES - 1,
        frame_rate=config.FPS,
    )
    scene.background = kb.Color(0.035, 0.045, 0.065)
    renderer = Blender(
        scene,
        scratch_root,
        adaptive_sampling=False,
        use_denoising=False,
        samples_per_pixel=1,
        motion_blur=0.0,
        verbose=False,
    )
    renderer.blender_scene.cycles.seed = seed
    auxiliary_layer = renderer.blender_scene.view_layers["AuxOutputs"]
    auxiliary_layer.use_pass_vector = False
    auxiliary_layer.use_pass_uv = False
    renderer.blender_scene.render.threads_mode = "FIXED"
    renderer.blender_scene.render.threads = 1
    renderer.blender_scene.view_settings.view_transform = "Standard"
    renderer.blender_scene.view_settings.look = "Medium High Contrast"
    renderer.blender_scene.view_settings.exposure = 0.0
    renderer.blender_scene.view_settings.gamma = 1.0

    floor = kb.Cube(
        name="background_floor",
        scale=(2.2, 2.2, 0.08),
        position=(0.0, 0.0, -0.28),
        material=kb.FlatMaterial(color=kb.Color(0.08, 0.10, 0.15)),
        static=True,
        background=True,
    )
    scene.add(floor)
    scene.camera = kb.PerspectiveCamera(
        name="camera",
        position=(0.0, 0.0, 7.2),
        look_at=(0.0, 0.0, 0.0),
        focal_length=48.0,
        sensor_width=36.0,
    )

    query_color_rgb = (
        (0.18, 0.50, 0.92),
        (0.95, 0.40, 0.18),
        (0.34, 0.78, 0.35),
        (0.72, 0.30, 0.88),
    )
    query_colors = tuple(kb.Color(*color) for color in query_color_rgb)
    object_records: list[dict[str, Any]] = []
    start_positions = [(-1.05, -0.72), (-0.90, 0.70), (0.92, -0.62), (1.02, 0.68)]
    end_positions = [(0.92, -0.62), (-1.05, -0.72), (1.02, 0.68), (-0.90, 0.70)]
    for index, (start_xy, end_xy, color) in enumerate(
        zip(start_positions, end_positions, query_colors)
    ):
        jitter = rng.uniform(-0.08, 0.08, size=4)
        start = (start_xy[0] + jitter[0], start_xy[1] + jitter[1], 0.0)
        end = (end_xy[0] + jitter[2], end_xy[1] + jitter[3], 0.0)
        obj = kb.Cube(
            name=f"query_object_{index}",
            scale=(0.40 + 0.02 * (index % 2), 0.40, 0.18),
            position=start,
            quaternion=_quat_z(float(rng.uniform(-0.25, 0.25))),
            material=kb.FlatMaterial(color=color),
            static=True,
        )
        obj.metadata["query_eligible"] = True
        scene.add(obj)
        start_angle = float(rng.uniform(-0.25, 0.25))
        end_angle = start_angle + float(rng.uniform(-0.9, 0.9))
        start_quaternion = _quat_z(start_angle)
        end_quaternion = _quat_z(end_angle)
        _insert_per_frame_motion(
            obj,
            start_position=start,
            end_position=end,
            start_quaternion=start_quaternion,
            end_quaternion=end_quaternion,
        )
        object_records.append(
            {
                "name": obj.name,
                "scale_xyz": [0.40 + 0.02 * (index % 2), 0.40, 0.18],
                "material_rgb": list(query_color_rgb[index]),
                "start_position": list(start),
                "end_position": list(end),
                "start_quaternion_wxyz": list(start_quaternion),
                "end_quaternion_wxyz": list(end_quaternion),
            }
        )

    occluder = kb.Cube(
        name="foreground_occluder_vertical",
        scale=(0.32, 1.72, 0.14),
        position=(-2.35, 0.0, 0.58),
        material=kb.FlatMaterial(color=kb.Color(0.78, 0.80, 0.84)),
        static=True,
    )
    occluder.metadata["query_eligible"] = False
    scene.add(occluder)
    _insert_per_frame_motion(
        occluder,
        start_position=(-2.35, 0.0, 0.58),
        end_position=(2.35, 0.0, 0.58),
    )

    horizontal = kb.Cube(
        name="foreground_occluder_horizontal",
        scale=(1.30, 0.20, 0.12),
        position=(0.0, 2.10, 0.50),
        material=kb.FlatMaterial(color=kb.Color(0.24, 0.27, 0.33)),
        static=True,
    )
    horizontal.metadata["query_eligible"] = False
    scene.add(horizontal)
    _insert_per_frame_motion(
        horizontal,
        start_position=(0.0, 2.10, 0.50),
        end_position=(0.0, -2.10, 0.50),
    )

    data_stack = renderer.render(
        return_layers=("rgba", "depth", "normal", "object_coordinates", "segmentation")
    )
    kb.compute_visibility(data_stack["segmentation"], scene.assets)
    visible_assets = [
        asset
        for asset in scene.foreground_assets
        if np.max(asset.metadata["visibility"]) > 0
    ]
    visible_assets = sorted(
        visible_assets,
        key=lambda asset: (-int(np.sum(asset.metadata["visibility"])), asset.name),
    )
    data_stack["segmentation"] = kb.adjust_segmentation_idxs(
        data_stack["segmentation"], scene.assets, visible_assets
    )
    for frame_index, frame in enumerate(data_stack["rgba"]):
        Image.fromarray(_uint8_rgb(frame), mode="RGB").save(
            rgb_root / f"frame_{frame_index:05d}.png", compress_level=9
        )

    tracks = _extract_tracks(
        data_stack=data_stack,
        scene=scene,
        visible_assets=visible_assets,
        seed=seed,
    )
    scene_config = config.canonical_configuration()
    scene_config["seed"] = seed
    scene_config["objects"] = object_records
    scene_config["occluders"] = [
        {
            "name": occluder.name,
            "scale_xyz": [0.32, 1.72, 0.14],
            "material_rgb": [0.78, 0.80, 0.84],
            "start_position": [-2.35, 0.0, 0.58],
            "end_position": [2.35, 0.0, 0.58],
        },
        {
            "name": horizontal.name,
            "scale_xyz": [1.30, 0.20, 0.12],
            "material_rgb": [0.24, 0.27, 0.33],
            "start_position": [0.0, 2.10, 0.50],
            "end_position": [0.0, -2.10, 0.50],
        },
    ]
    payload = {
        "schema": "task307-kubric-scene-bundle/1",
        "candidate_id": config.candidate_id(candidate_index),
        "seed": seed,
        "scene_config": scene_config,
        "tracks": tracks,
    }
    (output_root / "tracks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
