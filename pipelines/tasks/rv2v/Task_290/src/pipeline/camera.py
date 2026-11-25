from __future__ import annotations

import math
import re
from typing import Mapping, Sequence

from .config import REFERENCE_SCHEMA, SOURCE_CAMERA, TARGET_CAMERAS


_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?", re.I)
_AXIS_TRANSFORM = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def parse_extrinsic(value: str) -> list[list[float]]:
    numbers = [float(item) for item in _NUMBER.findall(value)]
    if len(numbers) != 16:
        raise ValueError("SynCam extrinsic must contain exactly 16 numbers")
    return [numbers[index : index + 4] for index in range(0, 16, 4)]


def _transpose(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[float(matrix[column][row]) for column in range(4)] for row in range(4)]


def _matmul(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> list[list[float]]:
    return [
        [sum(left[row][k] * right[k][column] for k in range(4)) for column in range(4)]
        for row in range(4)
    ]


def _inverse(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    augmented = [
        [float(value) for value in matrix[row]]
        + [1.0 if row == column else 0.0 for column in range(4)]
        for row in range(4)
    ]
    for column in range(4):
        pivot = max(range(column, 4), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("camera transform is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(4):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                current - factor * pivot_value
                for current, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [row[4:] for row in augmented]


def _publisher_camera_matrix(raw: Sequence[Sequence[float]]) -> list[list[float]]:
    transposed = _transpose(raw)
    order = (1, 2, 0, 3)
    converted = [[row[column] for column in order] for row in transposed]
    for row in range(3):
        converted[row][1] *= -1.0
    return converted


def relative_camera_poses(
    extrinsics: Mapping[str, Sequence[Sequence[float]]], source_camera: str
) -> dict[str, list[list[float]]]:
    """Reproduce the publisher vis_cam.py relative camera-to-world convention."""
    if source_camera not in extrinsics:
        raise ValueError(f"source camera is absent: {source_camera}")
    publisher_cameras = {
        camera: _publisher_camera_matrix(matrix)
        for camera, matrix in extrinsics.items()
    }
    source_world_to_camera = _inverse(publisher_cameras[source_camera])
    poses = {
        camera: _matmul(
            _AXIS_TRANSFORM,
            _matmul(source_world_to_camera, publisher_camera),
        )
        for camera, publisher_camera in publisher_cameras.items()
    }
    scale = max(abs(pose[row][3]) for pose in poses.values() for row in range(3))
    if scale > 1e-3:
        for pose in poses.values():
            for row in range(3):
                pose[row][3] /= scale
    return {
        camera: [[round(value, 10) for value in row] for row in pose]
        for camera, pose in poses.items()
    }


def _validated_pose(relative_pose: Sequence[Sequence[float]]) -> list[list[float]]:
    if len(relative_pose) != 4 or any(len(row) != 4 for row in relative_pose):
        raise ValueError("camera pose must be a 4x4 matrix")
    pose: list[list[float]] = []
    for row in relative_pose:
        converted: list[float] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("camera pose values must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("camera pose values must be finite")
            converted.append(number)
        pose.append(converted)
    if pose[3] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError("camera pose must use a homogeneous [0, 0, 0, 1] final row")
    return pose


def build_camera_pose_reference(
    target_camera: str,
    relative_pose: Sequence[Sequence[float]],
) -> dict[str, object]:
    """Build the complete model-visible stationary target-camera Reference."""
    if target_camera not in TARGET_CAMERAS:
        raise ValueError(f"unsupported target camera: {target_camera}")
    return {
        "schema_version": REFERENCE_SCHEMA,
        "reference_type": "stationary_target_camera_pose",
        "source_camera": SOURCE_CAMERA,
        "target_camera": target_camera,
        "coordinate_system": {
            "transform": "camera_to_world",
            "relative_to": "source_camera",
            "axis_transform_from_publisher": _AXIS_TRANSFORM,
            "translation_unit": "scene_normalized",
            "translation_normalization": (
                "scene_maximum_absolute_camera_translation"
            ),
        },
        "stationary": True,
        "camera_to_world": _validated_pose(relative_pose),
    }
