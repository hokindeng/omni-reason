"""Deterministic HOT3D object mesh, visibility, identity, and axis renderer."""

from __future__ import annotations

import colorsys
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    AMODAL_ALPHA,
    AMODAL_LINE_WIDTH,
    AXIS_LENGTH_METERS,
    FPS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MODAL_ALPHA,
    MODAL_LINE_WIDTH,
    OBJECT_PALETTE_RGB,
    RGB_STREAM,
)
from .hot3d import ClipExcluded, FramePayload, Mesh, decode_sparse_rle


def quaternion_matrix(quaternion_wxyz: list[float]) -> np.ndarray:
    try:
        quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ClipExcluded("invalid_pose_quaternion", repr(quaternion_wxyz)) from error
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ClipExcluded("invalid_pose_quaternion", repr(quaternion_wxyz))
    w, x, y, z = quaternion
    norm = w * w + x * x + y * y + z * z
    if norm <= 0:
        raise ClipExcluded("invalid_pose_quaternion", repr(quaternion_wxyz))
    scale = 2.0 / norm
    wx, wy, wz = scale * w * x, scale * w * y, scale * w * z
    xx, xy, xz = scale * x * x, scale * x * y, scale * x * z
    yy, yz, zz = scale * y * y, scale * y * z, scale * z * z
    return np.asarray(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def project_fisheye624(points_camera: np.ndarray, parameters: list[float]) -> np.ndarray:
    """Project camera-frame points using Project Aria's Fisheye624 equation."""
    points = np.asarray(points_camera, dtype=np.float64)
    calibration = np.asarray(parameters, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or calibration.shape != (15,)
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(calibration))
    ):
        raise ValueError("invalid Fisheye624 projection input")
    if np.any(points[:, 2] <= 1e-9):
        raise ClipExcluded("mesh_behind_camera", "one or more projected vertices have z<=0")
    a = points[:, 0] / points[:, 2]
    b = points[:, 1] / points[:, 2]
    radius = np.hypot(a, b)
    theta = np.arctan(radius)
    theta_squared = theta * theta
    polynomial = np.ones_like(theta)
    power = theta_squared.copy()
    for coefficient in calibration[3:9]:
        polynomial += float(coefficient) * power
        power *= theta_squared
    scale = np.ones_like(radius)
    nonzero = radius >= np.finfo(np.float64).eps
    scale[nonzero] = theta[nonzero] * polynomial[nonzero] / radius[nonzero]
    radial_x = a * scale
    radial_y = b * scale
    radial_squared = radial_x * radial_x + radial_y * radial_y
    radial_fourth = radial_squared * radial_squared
    p0, p1 = calibration[9:11]
    tangential = 2.0 * (radial_x * p0 + radial_y * p1)
    distorted_x = (
        radial_x
        + tangential * radial_x
        + radial_squared * p0
        + calibration[11] * radial_squared
        + calibration[12] * radial_fourth
    )
    distorted_y = (
        radial_y
        + tangential * radial_y
        + radial_squared * p1
        + calibration[13] * radial_squared
        + calibration[14] * radial_fourth
    )
    focal, center_x, center_y = calibration[:3]
    return np.stack(
        [focal * distorted_x + center_x, focal * distorted_y + center_y], axis=1
    )


def object_points_in_camera(
    points_object: np.ndarray,
    world_from_object: dict[str, Any],
    world_from_camera: dict[str, Any],
) -> np.ndarray:
    rotation_world_object = quaternion_matrix(world_from_object["quaternion_wxyz"])
    translation_world_object = np.asarray(world_from_object["translation_xyz"], dtype=np.float64)
    rotation_world_camera = quaternion_matrix(world_from_camera["quaternion_wxyz"])
    translation_world_camera = np.asarray(world_from_camera["translation_xyz"], dtype=np.float64)
    if (
        translation_world_object.shape != (3,)
        or translation_world_camera.shape != (3,)
        or not np.all(np.isfinite(translation_world_object))
        or not np.all(np.isfinite(translation_world_camera))
    ):
        raise ClipExcluded("invalid_pose_translation", "expected finite xyz vectors")
    points_world = np.asarray(points_object, dtype=np.float64) @ rotation_world_object.T
    points_world += translation_world_object
    return (points_world - translation_world_camera) @ rotation_world_camera


def stable_identity_colors(object_ids: tuple[str, ...]) -> dict[str, tuple[int, int, int]]:
    colors = list(OBJECT_PALETTE_RGB)
    index = 0
    while len(colors) < len(object_ids):
        hue = (index * 0.618033988749895) % 1.0
        candidate = tuple(
            round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.78, 0.95)
        )
        if candidate not in colors and candidate != (0, 0, 0):
            colors.append(candidate)
        index += 1
    return dict(zip(sorted(object_ids), colors))


def _alpha_layer(frame: np.ndarray, layer: np.ndarray, alpha: float) -> None:
    mask = np.any(layer != 0, axis=2)
    if np.any(mask):
        frame[mask] = np.rint(
            (1.0 - alpha) * frame[mask].astype(np.float32)
            + alpha * layer[mask].astype(np.float32)
        ).astype(np.uint8)


def _dashed_line(
    layer: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    color_bgr: tuple[int, int, int],
    width: int,
) -> None:
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        return
    delta = end - start
    distance = float(np.linalg.norm(delta))
    if distance <= 0.5 or distance > 4 * max(IMAGE_WIDTH, IMAGE_HEIGHT):
        return
    direction = delta / distance
    dash, gap = 8.0, 6.0
    offset = 0.0
    while offset < distance:
        segment_end = min(offset + dash, distance)
        left = tuple(np.rint(start + direction * offset).astype(int))
        right = tuple(np.rint(start + direction * segment_end).astype(int))
        cv2.line(layer, left, right, color_bgr, width, cv2.LINE_AA)
        offset += dash + gap


def _draw_object_mesh(
    frame: np.ndarray,
    mesh: Mesh,
    projected: np.ndarray,
    modal_mask: np.ndarray,
    color_rgb: tuple[int, int, int],
) -> None:
    color_bgr = tuple(reversed(color_rgb))
    amodal_layer = np.zeros_like(frame)
    modal_line_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for left_index, right_index in mesh.edges:
        left = projected[int(left_index)]
        right = projected[int(right_index)]
        _dashed_line(
            amodal_layer, left, right, color_bgr, AMODAL_LINE_WIDTH
        )
        if np.all(np.isfinite(left)) and np.all(np.isfinite(right)):
            distance = float(np.linalg.norm(right - left))
            if 0.5 < distance <= 4 * max(IMAGE_WIDTH, IMAGE_HEIGHT):
                cv2.line(
                    modal_line_mask,
                    tuple(np.rint(left).astype(int)),
                    tuple(np.rint(right).astype(int)),
                    255,
                    MODAL_LINE_WIDTH,
                    cv2.LINE_AA,
                )
    _alpha_layer(frame, amodal_layer, AMODAL_ALPHA)
    visible = (modal_line_mask > 0) & (modal_mask > 0)
    if np.any(visible):
        layer = np.zeros_like(frame)
        layer[visible] = color_bgr
        _alpha_layer(frame, layer, MODAL_ALPHA)


def _draw_axes(
    frame: np.ndarray,
    instance: dict[str, Any],
    camera: dict[str, Any],
) -> None:
    axis_points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [AXIS_LENGTH_METERS, 0.0, 0.0],
            [0.0, AXIS_LENGTH_METERS, 0.0],
            [0.0, 0.0, AXIS_LENGTH_METERS],
        ],
        dtype=np.float64,
    )
    camera_points = object_points_in_camera(
        axis_points,
        instance["T_world_from_object"],
        camera["T_world_from_camera"],
    )
    projected = project_fisheye624(
        camera_points, camera["calibration"]["projection_params"]
    )
    origin = tuple(np.rint(projected[0]).astype(int))
    for endpoint, color in zip(projected[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(
            frame,
            origin,
            tuple(np.rint(endpoint).astype(int)),
            color,
            3,
            cv2.LINE_AA,
        )


def render_frame(
    payload: FramePayload,
    meshes: dict[int, Mesh],
    colors: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    target = payload.image_bgr.copy()
    seen: set[str] = set()
    for bop_id_text, instances in sorted(payload.objects.items(), key=lambda item: int(item[0])):
        bop_id = int(bop_id_text)
        mesh = meshes.get(bop_id)
        if mesh is None:
            raise ClipExcluded("missing_object_model", f"bop_id={bop_id}")
        for instance in sorted(instances, key=lambda item: str(item["object_uid"])):
            identity = f"{bop_id}:{instance['object_uid']}"
            seen.add(identity)
            if identity not in colors:
                raise ClipExcluded("object_ledger_drift", identity)
            modal = instance.get("masks_modal", {}).get(RGB_STREAM)
            amodal = instance.get("masks_amodal", {}).get(RGB_STREAM)
            if modal is None or amodal is None:
                raise ClipExcluded(
                    "missing_object_annotation",
                    f"frame={payload.index} object={identity}",
                )
            modal_mask = decode_sparse_rle(modal)
            # Decode amodal too: this validates its RLE even though geometry is rendered from mesh.
            decode_sparse_rle(amodal)
            camera_vertices = object_points_in_camera(
                mesh.vertices,
                instance["T_world_from_object"],
                payload.camera["T_world_from_camera"],
            )
            projected = project_fisheye624(
                camera_vertices, payload.camera["calibration"]["projection_params"]
            )
            _draw_object_mesh(target, mesh, projected, modal_mask, colors[identity])
            _draw_axes(target, instance, payload.camera)
    if seen != set(colors):
        raise ClipExcluded("object_ledger_drift", f"frame={payload.index}")
    return target


def _encoder(destination: Path) -> subprocess.Popen[bytes]:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def encode_aligned_pair(
    payloads: Iterable[FramePayload],
    input_path: Path,
    target_path: Path,
    meshes: dict[int, Mesh],
    colors: dict[str, tuple[int, int, int]],
) -> int:
    input_process = _encoder(input_path)
    target_process = _encoder(target_path)
    if input_process.stdin is None or target_process.stdin is None:
        raise RuntimeError("failed to open ffmpeg stdin")
    count = 0
    try:
        for payload in payloads:
            target = render_frame(payload, meshes, colors)
            input_process.stdin.write(payload.image_bgr.tobytes())
            target_process.stdin.write(target.tobytes())
            count += 1
    except BaseException:
        input_process.stdin.close()
        target_process.stdin.close()
        input_process.wait()
        target_process.wait()
        raise
    input_process.stdin.close()
    target_process.stdin.close()
    input_status = input_process.wait()
    target_status = target_process.wait()
    if input_status != 0 or target_status != 0:
        raise RuntimeError(
            f"ffmpeg failed: input={input_status} target={target_status}"
        )
    return count
