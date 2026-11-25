"""TartanAir V2 adapter for Task 305's canonical camera-pose contract."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig
from .source import (
    SOURCE_TARTANAIR,
    LoadedScene,
    SceneRecord,
    canonical_json,
    mixed_candidate_sort_key,
    selected_frame_content_digest,
    sha256_file,
)
from .trajectory import select_best_window_start, validate_camera_to_world

if TYPE_CHECKING:
    from .source import SceneArchiveResolver

POSE_FORMAT = "tartanair-tx-ty-tz-qx-qy-qz-qw-camera-in-world-ned"
POSE_CONVERSION = "tartanair-ned-xyzw-to-task305-enu-opengl-c2w/v1"
CAMERA_NAME = "lcam_front"
IMAGE_NAME = re.compile(r"^([0-9]{6})_lcam_front\.png$")

# Raw world vectors are north/east/down; canonical vectors are east/north/up.
NED_TO_ENU = np.asarray(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# Canonical OpenGL camera (+X right, +Y up, -Z forward) to TartanAir's
# forward/right/down camera basis.
OPENGL_TO_TARTANAIR_CAMERA = np.asarray(
    [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _xyzw_rotation(quaternion: np.ndarray, *, tolerance: float) -> np.ndarray:
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("TartanAir quaternion must contain four finite xyzw values")
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("TartanAir quaternion has zero or invalid norm")
    if abs(norm - 1.0) > tolerance:
        raise ValueError("TartanAir quaternion is not unit length")
    x, y, z, w = quaternion / norm
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def tartanair_pose_to_canonical_c2w(
    row: np.ndarray | list[float] | tuple[float, ...],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Convert one camera-in-world NED/xyzw row to ENU/OpenGL c2w."""
    values = np.asarray(row, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("TartanAir pose row must contain seven finite values")
    raw_rotation = _xyzw_rotation(values[3:], tolerance=config.rotation_tolerance)
    canonical = np.eye(4, dtype=np.float64)
    canonical[:3, :3] = NED_TO_ENU @ raw_rotation @ OPENGL_TO_TARTANAIR_CAMERA
    canonical[:3, 3] = NED_TO_ENU @ values[:3]
    return validate_camera_to_world(canonical, config=config)


def parse_tartanair_pose_text(
    payload: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ...]:
    """Strictly parse the official whitespace-separated pose file."""
    if not isinstance(payload, str) or not payload:
        raise ValueError("TartanAir pose file must be non-empty UTF-8 text")
    lines = payload.splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError("TartanAir pose file must not contain blank rows")
    matrices: list[np.ndarray] = []
    for index, line in enumerate(lines):
        fields = line.split()
        if len(fields) != 7:
            raise ValueError(f"TartanAir pose row {index} does not have seven fields")
        try:
            row = [float(field) for field in fields]
        except ValueError as error:
            raise ValueError(
                f"TartanAir pose row {index} contains a non-numeric field"
            ) from error
        matrices.append(tartanair_pose_to_canonical_c2w(row, config=config))
    return tuple(matrices)


def _paired_images(scene_root: Path) -> tuple[Path, ...]:
    image_root = scene_root / f"image_{CAMERA_NAME}"
    if not image_root.is_dir():
        raise ValueError("TartanAir P### scene has no image_lcam_front directory")
    paths = sorted(path for path in image_root.iterdir() if path.is_file())
    observed: list[int] = []
    for path in paths:
        match = IMAGE_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"unexpected TartanAir lcam_front image name: {path.name}")
        observed.append(int(match[1]))
    if not paths or observed != list(range(len(paths))):
        raise ValueError("TartanAir image indices must be contiguous from 000000")
    return tuple(path.resolve() for path in paths)


def inspect_tartanair_scene(
    scene_root: str | Path,
    *,
    logical_id: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Census one extracted P### trajectory into a v2 content record."""
    root = Path(scene_root).resolve()
    if not root.is_dir() or re.fullmatch(r"P[0-9]+", root.name) is None:
        raise ValueError("TartanAir scene_root must be an extracted P### directory")
    mixed_candidate_sort_key(SOURCE_TARTANAIR, logical_id)
    environment, difficulty, trajectory, camera = logical_id.split("/")
    if root.name != trajectory or camera != CAMERA_NAME:
        raise ValueError("TartanAir extracted root/camera disagrees with logical_id")
    archive_scene_root = f"{environment}/{difficulty}/{trajectory}"
    pose_path = root / f"pose_{CAMERA_NAME}.txt"
    if not pose_path.is_file():
        raise ValueError("TartanAir P### scene has no pose_lcam_front.txt")
    matrices = parse_tartanair_pose_text(
        pose_path.read_text(encoding="utf-8"), config=config
    )
    image_paths = _paired_images(root)
    if len(image_paths) != len(matrices):
        raise ValueError("TartanAir image/pose counts do not pair one-to-one")
    geometry: tuple[int, int] | None = None
    for path in image_paths:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise ValueError("TartanAir lcam_front image must be RGB")
            current = image.size
        if geometry is None:
            geometry = current
        elif current != geometry:
            raise ValueError("TartanAir lcam_front images have mixed geometry")
    if geometry is None:
        raise ValueError("TartanAir scene has no paired RGB frames")
    width, height = geometry
    if width % 2 or height % 2:
        raise ValueError("TartanAir source geometry must have even dimensions")
    window_start = select_best_window_start(matrices, config=config)
    stop = window_start + config.frames_per_sample
    relative_paths = [path.relative_to(root).as_posix() for path in image_paths]
    selected_paths = relative_paths[window_start:stop]
    return {
        "scene_root": archive_scene_root,
        "pose_path": pose_path.relative_to(root).as_posix(),
        "pose_sha256": sha256_file(pose_path),
        "pose_format": POSE_FORMAT,
        "pose_conversion": POSE_CONVERSION,
        "image_directory": f"image_{CAMERA_NAME}",
        "camera_name": CAMERA_NAME,
        "image_width": width,
        "image_height": height,
        "source_frame_count": len(matrices),
        "window_start": window_start,
        "window_frame_count": config.frames_per_sample,
        "selected_frame_paths_sha256": hashlib.sha256(
            canonical_json(selected_paths).encode("utf-8")
        ).hexdigest(),
        "selected_frame_content_sha256": selected_frame_content_digest(
            selected_paths, image_paths[window_start:stop]
        ),
    }


def load_tartanair_scene(
    record: SceneRecord,
    resolver: SceneArchiveResolver,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> LoadedScene:
    """Resolve and verify a frozen TartanAir candidate from its exact archive."""
    scene_root = resolver.resolve_scene_root(record)
    pose_path = (scene_root / record.content.transforms_path).resolve()
    if scene_root not in pose_path.parents or not pose_path.is_file():
        raise ValueError("frozen TartanAir pose_path is absent or escapes scene_root")
    if sha256_file(pose_path) != record.content.transforms_sha256:
        raise ValueError("TartanAir pose SHA-256 disagrees with source inventory")
    matrices = parse_tartanair_pose_text(
        pose_path.read_text(encoding="utf-8"), config=config
    )
    if len(matrices) != record.content.source_frame_count:
        raise ValueError("TartanAir pose count disagrees with source inventory")
    selected_start = select_best_window_start(matrices, config=config)
    if selected_start != record.content.window_start:
        raise ValueError("TartanAir frozen window_start disagrees with pose selection")
    image_root = scene_root / record.content.image_directory
    image_paths = tuple(
        sorted(path.resolve() for path in image_root.iterdir() if path.is_file())
    )
    expected_names = tuple(
        f"{index:06d}_lcam_front.png"
        for index in range(selected_start, selected_start + config.frames_per_sample)
    )
    if tuple(path.name for path in image_paths) != expected_names:
        raise ValueError("TartanAir selected cache frame census disagrees")
    relative_paths = tuple(
        path.relative_to(scene_root).as_posix() for path in image_paths
    )
    paths_digest = hashlib.sha256(
        canonical_json(relative_paths).encode("utf-8")
    ).hexdigest()
    if paths_digest != record.content.selected_frame_paths_sha256:
        raise ValueError(
            "TartanAir selected frame-path digest disagrees with inventory"
        )
    content_digest = selected_frame_content_digest(relative_paths, image_paths)
    if content_digest != record.content.selected_frame_content_sha256:
        raise ValueError(
            "TartanAir selected frame-content digest disagrees with inventory"
        )
    return LoadedScene(
        record=record,
        scene_root=scene_root,
        transforms_path=pose_path,
        frame_paths=image_paths,
        frame_relative_paths=relative_paths,
        matrices=matrices,
        selected_frame_paths_override=image_paths,
        selected_relative_paths_override=relative_paths,
    )
