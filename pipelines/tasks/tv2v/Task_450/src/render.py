"""Deterministic Task_450 GLB scene bridge, rendering, encoding, and media checks."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections import OrderedDict
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # Mesa's persistent shader cache produced distinct first-use raster results
    # for the same llvmpipe build. Compile from the frozen stack every process.
    os.environ.setdefault("MESA_SHADER_CACHE_DISABLE", "true")

import pyrender
import trimesh
from PIL import Image

from src import config

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
EXPECTED_DISTRIBUTIONS = OrderedDict(
    [
        ("imageio", "2.37.0"),
        ("imageio-ffmpeg", "0.6.0"),
        ("numpy", "2.5.2"),
        ("Pillow", "11.3.0"),
        ("pyglet", "1.5.31"),
        ("PyOpenGL", "3.1.10"),
        ("pyrender", "0.1.45"),
        ("scipy", "1.16.2"),
        ("trimesh", "4.8.3"),
    ]
)


GLTF_Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def assert_runtime_versions() -> None:
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Task_450 requires Python 3.13")
    observed = OrderedDict(
        (name, importlib_metadata.version(name))
        for name in EXPECTED_DISTRIBUTIONS
    )
    if observed != EXPECTED_DISTRIBUTIONS:
        raise ValueError(
            f"renderer dependency mismatch: expected {EXPECTED_DISTRIBUTIONS}, "
            f"observed {observed}"
        )
    if not Path(FFMPEG_EXE).is_file():
        raise ValueError("imageio-ffmpeg bundled executable is missing")


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("cannot normalize zero or non-finite vector")
    return vector / norm


def camera_pose(frame_state: dict[str, float]) -> np.ndarray:
    azimuth = frame_state["azimuth_radians"]
    elevation = frame_state["elevation_radians"]
    radius = frame_state["radius"]
    roll = frame_state["roll_radians"]
    eye = np.array(
        [
            radius * math.cos(elevation) * math.cos(azimuth),
            radius * math.cos(elevation) * math.sin(azimuth),
            radius * math.sin(elevation),
        ],
        dtype=np.float64,
    )
    forward = _unit(-eye)
    reference_up = np.array([0.0, 0.0, 1.0])
    right = _unit(np.cross(forward, reference_up))
    up = _unit(np.cross(right, forward))
    rolled_right = math.cos(roll) * right + math.sin(roll) * up
    rolled_up = -math.sin(roll) * right + math.cos(roll) * up
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = rolled_right
    pose[:3, 1] = rolled_up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9):
        raise ValueError("camera rotation is not orthonormal")
    return pose


def _light_pose(position: tuple[float, float, float]) -> np.ndarray:
    state = {
        "azimuth_radians": math.atan2(position[1], position[0]),
        "elevation_radians": math.asin(
            position[2] / float(np.linalg.norm(position))
        ),
        "radius": float(np.linalg.norm(position)),
        "roll_radians": 0.0,
    }
    return camera_pose(state)


def load_normalized_scene(
    asset_path: str | Path,
) -> tuple[pyrender.Scene, dict[str, Any]]:
    loaded = trimesh.load_scene(
        str(asset_path),
        process=False,
        maintain_order=True,
    )
    if not loaded.geometry or not loaded.graph.nodes_geometry:
        raise ValueError("GLB contains no renderable geometry")
    source_bounds = np.asarray(loaded.bounds, dtype=np.float64)
    if source_bounds.shape != (2, 3) or not np.isfinite(source_bounds).all():
        raise ValueError("GLB bounds are invalid")
    corners = np.array(
        [
            [x, y, z, 1.0]
            for x in source_bounds[:, 0]
            for y in source_bounds[:, 1]
            for z in source_bounds[:, 2]
        ],
        dtype=np.float64,
    )
    bridged_corners = (GLTF_Y_UP_TO_Z_UP @ corners.T).T[:, :3]
    bounds = np.stack(
        [bridged_corners.min(axis=0), bridged_corners.max(axis=0)]
    )
    extents = bounds[1] - bounds[0]
    maximum = float(extents.max())
    if maximum <= 1e-8:
        raise ValueError("GLB has degenerate bounds")
    center = (bounds[0] + bounds[1]) / 2.0
    scale = config.NORMALIZED_MAX_EXTENT / maximum
    normalization = np.eye(4, dtype=np.float64)
    normalization[:3, :3] *= scale
    normalization[:3, 3] = -scale * center

    scene = pyrender.Scene(
        bg_color=np.array([*config.BACKGROUND_RGB, 255], dtype=np.float32) / 255.0,
        ambient_light=np.asarray(config.AMBIENT_LIGHT, dtype=np.float32),
    )
    mesh_nodes = 0
    triangle_count = 0
    normalized_transforms: list[list[float]] = []
    for node_name in sorted(loaded.graph.nodes_geometry):
        source_pose, geometry_name = loaded.graph[node_name]
        geometry = loaded.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        render_mesh = pyrender.Mesh.from_trimesh(geometry, smooth=False)
        pose = (
            normalization
            @ GLTF_Y_UP_TO_Z_UP
            @ np.asarray(source_pose, dtype=np.float64)
        )
        if not np.isfinite(pose).all():
            raise ValueError("GLB node transform is non-finite")
        scene.add(render_mesh, pose=pose, name=f"asset-{mesh_nodes:04d}")
        normalized_transforms.append(
            [round(float(value), 10) for value in pose.reshape(-1)]
        )
        mesh_nodes += 1
        triangle_count += len(geometry.faces)
    if mesh_nodes == 0 or triangle_count == 0:
        raise ValueError("GLB contains no non-empty triangle mesh")

    camera = pyrender.PerspectiveCamera(
        yfov=math.radians(config.VERTICAL_FOV_DEGREES),
        znear=config.Z_NEAR,
        zfar=config.Z_FAR,
        aspectRatio=1.0,
    )
    camera_node = scene.add(camera, pose=np.eye(4), name="task450-camera")
    lights = (
        ((4.0, -3.0, 5.0), 3.0),
        ((-4.0, -1.0, 2.5), 2.2),
        ((1.0, 4.0, -2.0), 1.5),
    )
    for index, (position, intensity) in enumerate(lights):
        light = pyrender.DirectionalLight(
            color=np.ones(3, dtype=np.float32), intensity=intensity
        )
        scene.add(light, pose=_light_pose(position), name=f"fixed-light-{index}")

    facts: dict[str, Any] = OrderedDict(
        [
            (
                "source_gltf_bounds",
                [[round(float(v), 10) for v in row] for row in source_bounds],
            ),
            ("source_up_axis", "y"),
            ("world_up_axis", "z"),
            (
                "source_y_up_to_world_z_up_matrix",
                [
                    [round(float(v), 10) for v in row]
                    for row in GLTF_Y_UP_TO_Z_UP
                ],
            ),
            ("bridged_bounds", [[round(float(v), 10) for v in row] for row in bounds]),
            ("bridged_extents", [round(float(v), 10) for v in extents]),
            ("normalization_center", [round(float(v), 10) for v in center]),
            ("normalization_scale", round(scale, 12)),
            ("mesh_nodes", mesh_nodes),
            ("triangle_count", triangle_count),
            ("normalized_model_matrices", normalized_transforms),
        ]
    )
    return scene, {"camera_node": camera_node, "facts": facts}


def deterministic_mesh_node_order(scene: pyrender.Scene) -> list[Any]:
    """Match pyrender's draw policy with a stable tie-break for equal distances."""
    camera_location = scene.get_pose(scene.main_camera_node)[:3, 3]
    solid_nodes: list[Any] = []
    transparent_nodes: list[Any] = []
    for node in scene.mesh_nodes:
        if node.mesh.is_transparent:
            transparent_nodes.append(node)
        else:
            solid_nodes.append(node)

    def key(node: Any) -> tuple[float, str]:
        distance = float(
            np.linalg.norm(scene.get_pose(node)[:3, 3] - camera_location)
        )
        return (-distance, node.name or "")

    solid_nodes.sort(key=key)
    transparent_nodes.sort(key=key)
    return solid_nodes + transparent_nodes


def render_frames(
    asset_path: str | Path,
    *,
    trajectory_variant: int,
    frame_root: str | Path,
) -> dict[str, Any]:
    output = Path(frame_root)
    output.mkdir(parents=True, exist_ok=False)
    scene, bridge = load_normalized_scene(asset_path)
    camera_node = bridge["camera_node"]
    renderer = pyrender.OffscreenRenderer(
        viewport_width=config.WIDTH,
        viewport_height=config.HEIGHT,
        point_size=1.0,
    )
    # pyrender 0.1.45 sorts a set of mesh nodes by distance alone. Equal-distance
    # nodes therefore inherit process-address order, which changes alpha blending
    # for some multi-node GLBs. Keep its solid-before-transparent policy while
    # adding the stable node name as the tie-break.
    renderer._renderer._sorted_mesh_nodes = deterministic_mesh_node_order
    occupancies: list[float] = []
    luminance_stdev: list[float] = []
    try:
        for frame_index in range(config.TARGET_FRAMES):
            state = config.frame_state(trajectory_variant, frame_index)
            scene.set_pose(camera_node, camera_pose(state))
            color, depth = renderer.render(
                scene,
                flags=pyrender.RenderFlags.RGBA
                | pyrender.RenderFlags.SKIP_CULL_FACES,
            )
            if color.shape[2] == 4:
                alpha = color[:, :, 3:4].astype(np.float32) / 255.0
                background = np.asarray(
                    config.BACKGROUND_RGB, dtype=np.float32
                ).reshape(1, 1, 3)
                rgb = (
                    color[:, :, :3].astype(np.float32) * alpha
                    + background * (1.0 - alpha)
                ).round().clip(0, 255).astype(np.uint8)
            else:
                rgb = color[:, :, :3]
            occupancy = float(np.count_nonzero(depth > 0.0) / depth.size)
            if not config.MIN_OCCUPANCY <= occupancy <= config.MAX_OCCUPANCY:
                raise ValueError(
                    f"frame {frame_index} occupancy {occupancy:.6f} is invalid"
                )
            stdev = float(rgb.astype(np.float32).std())
            if not math.isfinite(stdev) or stdev < 3.0:
                raise ValueError(f"frame {frame_index} is blank or near-uniform")
            occupancies.append(occupancy)
            luminance_stdev.append(stdev)
            Image.fromarray(rgb, mode="RGB").save(
                output / f"frame_{frame_index:06d}.png",
                compress_level=6,
            )
    finally:
        renderer.delete()
    return OrderedDict(
        [
            ("scene_bridge", bridge["facts"]),
            ("minimum_occupancy", round(min(occupancies), 9)),
            ("maximum_occupancy", round(max(occupancies), 9)),
            ("minimum_frame_rgb_stdev", round(min(luminance_stdev), 6)),
        ]
    )


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def encode_video(
    frame_root: str | Path,
    output_path: str | Path,
    *,
    num_frames: int,
) -> None:
    command = [
        FFMPEG_EXE,
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(config.FPS),
        "-start_number",
        "0",
        "-i",
        str(Path(frame_root) / "frame_%06d.png"),
        "-frames:v",
        str(num_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "1",
        "-keyint_min",
        "1",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(output_path),
    ]
    _run(command)


def probe_video(path: str | Path) -> OrderedDict[str, object]:
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        metadata = reader.get_meta_data()
        num_frames = reader.count_frames()
    finally:
        reader.close()
    width, height = metadata["size"]
    fps = float(metadata["fps"])
    return OrderedDict(
        [
            ("file", Path(path).name),
            ("width", int(width)),
            ("height", int(height)),
            ("fps", int(fps) if fps.is_integer() else fps),
            ("num_frames", int(num_frames)),
        ]
    )


def _frame_md5(path: str | Path, *, limit: int | None = None) -> list[str]:
    command = [
        FFMPEG_EXE,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
    ]
    if limit is not None:
        command += ["-frames:v", str(limit)]
    command += ["-f", "framemd5", "-"]
    result = _run(command)
    return [
        line.split(",")[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


def assert_exact_decoded_prefix(
    input_path: str | Path, target_path: str | Path
) -> None:
    input_hashes = _frame_md5(input_path)
    target_hashes = _frame_md5(target_path, limit=config.INPUT_FRAMES)
    if len(input_hashes) != config.INPUT_FRAMES:
        raise ValueError("Input decoded frame count differs from contract")
    if input_hashes != target_hashes:
        raise ValueError("Input is not an exact decoded-frame prefix of Target")
