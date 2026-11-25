"""Stable Task 316 surface-state palette and same-view overlay composition."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from .camera import CameraCalibration, project_distorted_points
from .config import ContactPolicy, SURFACE_PALETTE_RGB
from .rasterizer import (
    composite_categorical_overlay,
    rasterize_distorted_mesh_layers,
)


class SurfaceCode(IntEnum):
    OBJECT = 1
    LEFT = 2
    RIGHT = 3
    LEFT_PROXIMITY = 4
    LEFT_CONTACT = 5
    RIGHT_PROXIMITY = 6
    RIGHT_CONTACT = 7
    OBJECT_LEFT_PROXIMITY = 8
    OBJECT_LEFT_CONTACT = 9
    OBJECT_RIGHT_PROXIMITY = 10
    OBJECT_RIGHT_CONTACT = 11
    OBJECT_BOTH_PROXIMITY = 12
    OBJECT_BOTH_CONTACT = 13


MANO_SKELETON_EDGES = tuple(
    (start, end)
    for finger_start in (1, 5, 9, 13, 17)
    for start, end in (
        (0, finger_start),
        (finger_start, finger_start + 1),
        (finger_start + 1, finger_start + 2),
        (finger_start + 2, finger_start + 3),
    )
)


def _palette_and_alpha():
    palette = np.zeros((256, 3), dtype=np.uint8)
    alpha = np.zeros(256, dtype=np.uint8)
    opacity_by_code = {
        SurfaceCode.OBJECT: 68,
        SurfaceCode.LEFT: 76,
        SurfaceCode.RIGHT: 76,
        SurfaceCode.LEFT_PROXIMITY: 178,
        SurfaceCode.LEFT_CONTACT: 210,
        SurfaceCode.RIGHT_PROXIMITY: 178,
        SurfaceCode.RIGHT_CONTACT: 210,
        SurfaceCode.OBJECT_LEFT_PROXIMITY: 178,
        SurfaceCode.OBJECT_LEFT_CONTACT: 210,
        SurfaceCode.OBJECT_RIGHT_PROXIMITY: 178,
        SurfaceCode.OBJECT_RIGHT_CONTACT: 210,
        SurfaceCode.OBJECT_BOTH_PROXIMITY: 190,
        SurfaceCode.OBJECT_BOTH_CONTACT: 220,
    }
    for code, opacity in opacity_by_code.items():
        palette[int(code)] = SURFACE_PALETTE_RGB[int(code)][::-1]
        alpha[int(code)] = opacity
    return palette, alpha


PALETTE_BGR, ALPHA_NUMERATORS = _palette_and_alpha()


@dataclass(frozen=True)
class RenderedGeometryFrame:
    bgr: np.ndarray
    support: np.ndarray
    surface_codes: np.ndarray
    depth_m: np.ndarray
    xray_patch_mask: np.ndarray


def classify_surface_faces(
    faces,
    vertex_distances_m,
    *,
    exact_minimum_distance_m: float,
    nearest_face_index: int | None,
    intersects: bool,
    intersection_face_indices,
    policy: ContactPolicy,
) -> np.ndarray:
    """Classify one mesh's faces while retaining FCL interior witnesses."""

    raw_faces = np.asarray(faces)
    distances = np.asarray(vertex_distances_m, dtype=np.float64)
    raw_intersection_faces = np.asarray(intersection_face_indices)
    if (
        raw_faces.ndim != 2
        or raw_faces.shape[1] != 3
        or not np.issubdtype(raw_faces.dtype, np.integer)
    ):
        raise ValueError("surface faces must be an integer (M,3) array")
    faces = raw_faces.astype(np.int64, copy=False)
    if (
        distances.ndim != 1
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
        or np.any(faces < 0)
        or np.any(faces >= len(distances))
    ):
        raise ValueError("surface vertex distances or face indices are invalid")
    if (
        not np.isfinite(exact_minimum_distance_m)
        or exact_minimum_distance_m < 0
        or not isinstance(intersects, (bool, np.bool_))
    ):
        raise ValueError("exact surface distance/intersection evidence is invalid")
    if raw_intersection_faces.ndim != 1 or (
        len(raw_intersection_faces)
        and not np.issubdtype(raw_intersection_faces.dtype, np.integer)
    ):
        raise ValueError(
            "intersection face indices must be a one-dimensional integer array"
        )
    intersection_faces = raw_intersection_faces.astype(np.int64, copy=False)
    if np.any(intersection_faces < 0) or np.any(intersection_faces >= len(faces)):
        raise ValueError("intersection face indices are out of range")
    if nearest_face_index is not None and not 0 <= nearest_face_index < len(faces):
        raise ValueError("nearest face index is out of range")

    face_minimum = distances[faces].min(axis=1)
    states = np.zeros(len(faces), dtype=np.uint8)
    states[face_minimum <= policy.proximity_threshold_m] = 1
    states[face_minimum <= policy.contact_threshold_m] = 2
    if (
        exact_minimum_distance_m <= policy.proximity_threshold_m
        and nearest_face_index is not None
    ):
        states[nearest_face_index] = max(states[nearest_face_index], 1)
    if (
        exact_minimum_distance_m <= policy.contact_threshold_m
        and nearest_face_index is not None
    ):
        states[nearest_face_index] = 2
    if intersects:
        if not len(intersection_faces):
            raise ValueError(
                "an intersecting mesh requires intersection face witnesses"
            )
        states[intersection_faces] = 2
    elif len(intersection_faces):
        raise ValueError("non-intersecting geometry cannot contain intersection faces")
    states.setflags(write=False)
    return states


def hand_surface_codes(side: str, states) -> np.ndarray:
    states = np.asarray(states)
    if states.ndim != 1 or not np.isin(states, [0, 1, 2]).all():
        raise ValueError("surface states must be a one-dimensional array in {0,1,2}")
    if side == "left":
        codes = np.array(
            [SurfaceCode.LEFT, SurfaceCode.LEFT_PROXIMITY, SurfaceCode.LEFT_CONTACT],
            dtype=np.uint8,
        )
    elif side == "right":
        codes = np.array(
            [SurfaceCode.RIGHT, SurfaceCode.RIGHT_PROXIMITY, SurfaceCode.RIGHT_CONTACT],
            dtype=np.uint8,
        )
    else:
        raise ValueError("surface side must be left or right")
    return codes[states.astype(np.int64, copy=False)]


def object_surface_codes(left_states, right_states) -> np.ndarray:
    """Encode per-hand object patches, including explicitly attributable overlap."""

    left = np.asarray(left_states)
    right = np.asarray(right_states)
    if (
        left.shape != right.shape
        or left.ndim != 1
        or not np.isin(left, [0, 1, 2]).all()
        or not np.isin(right, [0, 1, 2]).all()
    ):
        raise ValueError(
            "left/right object states must be equal one-dimensional {0,1,2} arrays"
        )
    result = np.full(left.shape, SurfaceCode.OBJECT, dtype=np.uint8)
    result[(left == 1) & (right == 0)] = SurfaceCode.OBJECT_LEFT_PROXIMITY
    result[(left == 2) & (right == 0)] = SurfaceCode.OBJECT_LEFT_CONTACT
    result[(right == 1) & (left == 0)] = SurfaceCode.OBJECT_RIGHT_PROXIMITY
    result[(right == 2) & (left == 0)] = SurfaceCode.OBJECT_RIGHT_CONTACT
    both = (left > 0) & (right > 0)
    result[both & (left < 2) & (right < 2)] = SurfaceCode.OBJECT_BOTH_PROXIMITY
    result[both & ((left == 2) | (right == 2))] = SurfaceCode.OBJECT_BOTH_CONTACT
    return result


def _draw_projected_lines(frame, points_world, edges, calibration, color, thickness):
    points = np.asarray(points_world, dtype=np.float64)
    projected, _, valid = project_distorted_points(points, calibration)
    for start, end in edges:
        if valid[start] and valid[end]:
            cv2.line(
                frame,
                tuple(np.rint(projected[start]).astype(int)),
                tuple(np.rint(projected[end]).astype(int)),
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )
    for index in range(len(points)):
        if valid[index]:
            cv2.circle(
                frame,
                tuple(np.rint(projected[index]).astype(int)),
                2,
                color,
                -1,
                lineType=cv2.LINE_AA,
            )


def render_geometry_frame(
    frame_bgr,
    geometries,
    calibration: CameraCalibration,
    *,
    left_joints_world=None,
    right_joints_world=None,
    object_rotation=None,
    object_translation=None,
    object_axis_length_m: float = 0.08,
    pixel_lookup=None,
) -> RenderedGeometryFrame:
    """Composite z-buffered surfaces, x-ray skeletons, and object 6DoF axes."""

    frame = np.asarray(frame_bgr)
    if (
        frame.shape != (calibration.height, calibration.width, 3)
        or frame.dtype != np.uint8
    ):
        raise ValueError("source frame must match calibrated HxWx3 uint8 BGR geometry")
    base_code_map = np.zeros(256, dtype=np.uint8)
    base_code_map[
        [
            SurfaceCode.OBJECT,
            SurfaceCode.OBJECT_LEFT_PROXIMITY,
            SurfaceCode.OBJECT_LEFT_CONTACT,
            SurfaceCode.OBJECT_RIGHT_PROXIMITY,
            SurfaceCode.OBJECT_RIGHT_CONTACT,
            SurfaceCode.OBJECT_BOTH_PROXIMITY,
            SurfaceCode.OBJECT_BOTH_CONTACT,
        ]
    ] = SurfaceCode.OBJECT
    base_code_map[
        [SurfaceCode.LEFT, SurfaceCode.LEFT_PROXIMITY, SurfaceCode.LEFT_CONTACT]
    ] = SurfaceCode.LEFT
    base_code_map[
        [SurfaceCode.RIGHT, SurfaceCode.RIGHT_PROXIMITY, SurfaceCode.RIGHT_CONTACT]
    ] = SurfaceCode.RIGHT
    base_geometries = []
    patch_geometries = []
    for vertices, faces, face_codes in geometries:
        faces = np.asarray(faces)
        face_codes = np.asarray(face_codes)
        if face_codes.ndim != 1 or face_codes.shape != (len(faces),):
            raise ValueError("visualization face codes must match the geometry faces")
        if not np.issubdtype(face_codes.dtype, np.integer):
            raise ValueError("visualization face codes must be integers")
        face_codes = face_codes.astype(np.uint8, copy=False)
        base_codes = base_code_map[face_codes]
        if np.any(base_codes == 0):
            raise ValueError(
                "visualization face codes contain an unknown surface category"
            )
        base_geometries.append((vertices, faces, base_codes))
        patch = face_codes != base_codes
        if patch.any():
            patch_geometries.append((vertices, faces[patch], face_codes[patch]))

    base_codes, base_depth = rasterize_distorted_mesh_layers(
        base_geometries,
        calibration,
        pixel_lookup=pixel_lookup,
    )
    rendered, _ = composite_categorical_overlay(
        frame,
        base_codes,
        PALETTE_BGR,
        ALPHA_NUMERATORS,
    )
    codes = base_codes.copy()
    depth = base_depth.copy()
    xray_patch_mask = np.zeros(base_codes.shape, dtype=bool)
    if patch_geometries:
        patch_codes, patch_depth = rasterize_distorted_mesh_layers(
            patch_geometries,
            calibration,
            pixel_lookup=pixel_lookup,
        )
        rendered, xray_patch_mask = composite_categorical_overlay(
            rendered,
            patch_codes,
            PALETTE_BGR,
            ALPHA_NUMERATORS,
        )
        codes[xray_patch_mask] = patch_codes[xray_patch_mask]
        depth[xray_patch_mask] = patch_depth[xray_patch_mask]
    for code in np.unique(codes):
        if code == 0:
            continue
        mask = (codes == code).astype(np.uint8)
        outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        rendered[outline != 0] = PALETTE_BGR[code]

    if left_joints_world is not None:
        _draw_projected_lines(
            rendered,
            left_joints_world,
            MANO_SKELETON_EDGES,
            calibration,
            tuple(int(value) for value in PALETTE_BGR[SurfaceCode.LEFT]),
            2,
        )
    if right_joints_world is not None:
        _draw_projected_lines(
            rendered,
            right_joints_world,
            MANO_SKELETON_EDGES,
            calibration,
            tuple(int(value) for value in PALETTE_BGR[SurfaceCode.RIGHT]),
            2,
        )
    if object_rotation is not None or object_translation is not None:
        rotation = np.asarray(object_rotation, dtype=np.float64)
        translation = np.asarray(object_translation, dtype=np.float64)
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()
            or not np.isfinite(object_axis_length_m)
            or object_axis_length_m <= 0
        ):
            raise ValueError("object axis transform/length is invalid")
        axes = np.vstack(
            [translation, translation + object_axis_length_m * rotation[:, :3].T]
        )
        projected, _, valid = project_distorted_points(axes, calibration)
        for endpoint, color in zip(
            range(1, 4),
            ((0, 0, 255), (0, 255, 0), (255, 0, 0)),
            strict=True,
        ):
            if valid[0] and valid[endpoint]:
                cv2.line(
                    rendered,
                    tuple(np.rint(projected[0]).astype(int)),
                    tuple(np.rint(projected[endpoint]).astype(int)),
                    color,
                    3,
                    lineType=cv2.LINE_AA,
                )
    support = np.any(rendered != frame, axis=2)
    return RenderedGeometryFrame(
        bgr=rendered,
        support=support,
        surface_codes=codes,
        depth_m=depth,
        xray_patch_mask=xray_patch_mask,
    )
