from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import h5py
import numpy as np
from PIL import Image


MAX_RIGID_CONVEX_PENETRATION_M = 0.005
CONVEX_MODELS = frozenset({
    "cone", "cube", "cylinder", "pyramid", "sphere", "triangular_prism",
})


@dataclass(frozen=True)
class ConvexGeometry:
    vertices: np.ndarray
    face_normals: np.ndarray
    edge_directions: np.ndarray


@dataclass(frozen=True)
class FrameState:
    rgb: np.ndarray
    id_image: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    position_a: np.ndarray
    position_b: np.ndarray
    velocity_a: np.ndarray
    velocity_b: np.ndarray
    projection: np.ndarray
    camera: np.ndarray

    @property
    def relative_velocity(self) -> np.ndarray:
        return self.velocity_b - self.velocity_a

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.relative_velocity))


def _scalar(value: Any) -> Any:
    array = np.asarray(value)
    result = array.reshape(-1)[0]
    return result.item() if hasattr(result, "item") else result


def _object_id(value: Any) -> int:
    return int(_scalar(value))


def _decode_image(dataset: h5py.Dataset) -> np.ndarray:
    value = dataset[()]
    if isinstance(value, bytes):
        encoded = value
    elif isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[-1] in (3, 4):
        return np.asarray(value)[..., :3].astype(np.uint8)
    else:
        encoded = np.asarray(value).tobytes()
    with Image.open(BytesIO(encoded)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _frame_keys(handle: h5py.File) -> list[str]:
    return sorted(handle["frames"].keys(), key=lambda item: int(item))


def inspect_source(path: str) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        frame_keys = _frame_keys(handle)
        if not frame_keys:
            raise ValueError("source contains no frames")
        first_frame = handle[f"frames/{frame_keys[0]}"]
        first_rgb = _decode_image(first_frame["images/_img"])
        first_id = _decode_image(first_frame["images/_id"])
        if first_rgb.shape != first_id.shape or first_rgb.ndim != 3 or first_rgb.shape[2] != 3:
            raise ValueError("first RGB and instance-ID images must have the same HxWx3 shape")
        ids = [_object_id(item) for item in handle["static/object_ids"][()]]
        target_id = _object_id(handle["static/target_id"][()])
        zone_id = _object_id(handle["static/zone_id"][()])
        if target_id not in ids or zone_id not in ids or target_id == zone_id:
            raise ValueError("target_id and zone_id must be distinct members of object_ids")
        model_names = []
        if "model_names" in handle["static"]:
            for value in handle["static/model_names"][()]:
                raw = value.item() if hasattr(value, "item") else value
                model_names.append(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        return {
            "frame_keys": frame_keys, "object_ids": ids,
            "frame_width": int(first_rgb.shape[1]), "frame_height": int(first_rgb.shape[0]),
            "target_id": target_id, "zone_id": zone_id,
            "target_index": ids.index(target_id), "zone_index": ids.index(zone_id),
            "target_model": model_names[ids.index(target_id)] if len(model_names) == len(ids) else "unknown",
            "zone_model": model_names[ids.index(zone_id)] if len(model_names) == len(ids) else "unknown",
        }


def _canonical_axes(values: np.ndarray, decimals: int = 5) -> np.ndarray:
    axes = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-8]
    if not len(axes):
        return np.empty((0, 3), dtype=np.float64)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    dominant = np.argmax(np.abs(axes), axis=1)
    signs = np.where(axes[np.arange(len(axes)), dominant] < 0.0, -1.0, 1.0)
    axes *= signs[:, None]
    return np.unique(np.round(axes, decimals=decimals), axis=0)


def convex_geometry(vertices: np.ndarray, faces: np.ndarray, scale: np.ndarray) -> ConvexGeometry:
    scaled = np.asarray(vertices, dtype=np.float64) * np.asarray(scale, dtype=np.float64)[:3]
    triangles = scaled[np.asarray(faces, dtype=np.int64)]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    third = triangles[:, 2] - triangles[:, 1]
    return ConvexGeometry(
        vertices=np.unique(np.round(scaled, decimals=7), axis=0),
        face_normals=_canonical_axes(np.cross(first, second)),
        edge_directions=_canonical_axes(np.concatenate((first, second, third), axis=0)),
    )


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(item) for item in np.asarray(quaternion).reshape(-1)[:4])
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        raise ValueError("object rotation quaternion has zero norm")
    scale = 2.0 / norm
    return np.array([
        [1.0 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)],
        [scale * (x * y + z * w), 1.0 - scale * (x * x + z * z), scale * (y * z - x * w)],
        [scale * (x * z - y * w), scale * (y * z + x * w), 1.0 - scale * (x * x + y * y)],
    ])


def convex_penetration_depth(
    geometry_a: ConvexGeometry,
    geometry_b: ConvexGeometry,
    *,
    position_a: np.ndarray,
    rotation_a: np.ndarray,
    position_b: np.ndarray,
    rotation_b: np.ndarray,
) -> float:
    """Return SAT overlap depth for two convex meshes, or zero when separated."""
    matrix_a = _rotation_matrix(rotation_a)
    matrix_b = _rotation_matrix(rotation_b)
    vertices_a = geometry_a.vertices @ matrix_a.T + np.asarray(position_a)[:3]
    vertices_b = geometry_b.vertices @ matrix_b.T + np.asarray(position_b)[:3]
    normals_a = geometry_a.face_normals @ matrix_a.T
    normals_b = geometry_b.face_normals @ matrix_b.T
    edges_a = geometry_a.edge_directions @ matrix_a.T
    edges_b = geometry_b.edge_directions @ matrix_b.T
    crossed = np.cross(edges_a[:, None, :], edges_b[None, :, :]).reshape(-1, 3)
    axes = _canonical_axes(np.concatenate((normals_a, normals_b, crossed), axis=0))
    minimum_overlap = float("inf")
    for axis in axes:
        projection_a = vertices_a @ axis
        projection_b = vertices_b @ axis
        overlap = min(float(projection_a.max()), float(projection_b.max())) - max(
            float(projection_a.min()), float(projection_b.min())
        )
        if overlap <= 0.0:
            return 0.0
        minimum_overlap = min(minimum_overlap, overlap)
    if not np.isfinite(minimum_overlap):
        raise ValueError("convex penetration screen produced no separating axes")
    return minimum_overlap


def rigid_convex_penetration_summary(handle: h5py.File, info: dict[str, Any]) -> dict[str, Any]:
    checked = info["target_model"] in CONVEX_MODELS and info["zone_model"] in CONVEX_MODELS
    result: dict[str, Any] = {
        "rigid_convex_penetration_checked": checked,
        "rigid_convex_penetration_method": "mesh-sat-v1" if checked else "not-applicable",
        "rigid_convex_penetration_limit_m": MAX_RIGID_CONVEX_PENETRATION_M,
        "max_rigid_convex_penetration_m": None,
    }
    if not checked:
        return result
    mesh = handle["static/mesh"]
    target_index = info["target_index"]
    zone_index = info["zone_index"]
    geometry_a = convex_geometry(
        mesh[f"vertices_{target_index}"][()], mesh[f"faces_{target_index}"][()],
        handle["static/scale"][target_index],
    )
    geometry_b = convex_geometry(
        mesh[f"vertices_{zone_index}"][()], mesh[f"faces_{zone_index}"][()],
        handle["static/scale"][zone_index],
    )
    maximum = 0.0
    maximum_frame = None
    for key in info["frame_keys"]:
        objects = handle[f"frames/{key}/objects"]
        depth = convex_penetration_depth(
            geometry_a, geometry_b,
            position_a=objects["positions"][target_index],
            rotation_a=objects["rotations"][target_index],
            position_b=objects["positions"][zone_index],
            rotation_b=objects["rotations"][zone_index],
        )
        if depth > maximum:
            maximum = depth
            maximum_frame = key
    result["max_rigid_convex_penetration_m"] = round(maximum, 9)
    if maximum > MAX_RIGID_CONVEX_PENETRATION_M:
        raise ValueError(
            f"designated objects penetrate by {maximum:.6f} m in frame {maximum_frame}; "
            f"limit is {MAX_RIGID_CONVEX_PENETRATION_M:.6f} m"
        )
    return result


def _particle_vector(frame: h5py.Group, group_name: str, object_id: int) -> np.ndarray | None:
    if group_name not in frame:
        return None
    group = frame[group_name]
    key = str(object_id)
    if not isinstance(group, h5py.Group) or key not in group:
        return None
    values = np.asarray(group[key][()], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3 or values.shape[0] == 0:
        raise ValueError(f"invalid {group_name}/{key} particle array")
    return values[:, :3].mean(axis=0)


def load_frame(handle: h5py.File, info: dict[str, Any], frame_key: str) -> FrameState:
    frame = handle[f"frames/{frame_key}"]
    rgb = _decode_image(frame["images/_img"])
    id_image = _decode_image(frame["images/_id"])
    expected_shape = (info["frame_height"], info["frame_width"], 3)
    if rgb.shape != expected_shape or id_image.shape != expected_shape:
        raise ValueError(
            f"frame {frame_key} image shape mismatch: RGB {rgb.shape}, ID {id_image.shape}, "
            f"expected {expected_shape}"
        )
    colors = np.asarray(handle["static/object_segmentation_colors"][()], dtype=np.uint8)[:, :3]
    color_a = colors[info["target_index"]]
    color_b = colors[info["zone_index"]]
    mask_a = np.all(id_image[:, :, :3] == color_a.reshape(1, 1, 3), axis=2)
    mask_b = np.all(id_image[:, :, :3] == color_b.reshape(1, 1, 3), axis=2)
    if not mask_a.any() or not mask_b.any():
        raise ValueError(f"designated object invisible in frame {frame_key}")
    positions = np.asarray(frame["objects/positions"][()], dtype=np.float64)[:, :3]
    velocities = np.asarray(frame["objects/velocities"][()], dtype=np.float64)[:, :3]
    pos_a = _particle_vector(frame, "particles", info["target_id"])
    vel_a = _particle_vector(frame, "velocities", info["target_id"])
    flex = pos_a is not None or vel_a is not None
    if flex and (pos_a is None or vel_a is None):
        raise ValueError("Flex target requires both particle positions and velocities")
    if not flex:
        pos_a = positions[info["target_index"]]
        vel_a = velocities[info["target_index"]]
    return FrameState(
        rgb=rgb, id_image=id_image, mask_a=mask_a, mask_b=mask_b,
        position_a=np.asarray(pos_a), position_b=positions[info["zone_index"]],
        velocity_a=np.asarray(vel_a), velocity_b=velocities[info["zone_index"]],
        projection=np.asarray(frame["camera_matrices/projection_matrix"][()], dtype=np.float64).reshape(4, 4),
        camera=np.asarray(frame["camera_matrices/camera_matrix"][()], dtype=np.float64).reshape(4, 4),
    )


def project(position: np.ndarray, projection: np.ndarray, camera: np.ndarray, width: int, height: int) -> np.ndarray:
    point = np.append(np.asarray(position, dtype=np.float64)[:3], 1.0)
    clip = projection @ camera @ point
    if abs(float(clip[3])) < 1e-12:
        raise ValueError("point projects to clip.w=0")
    ndc = clip[:3] / clip[3]
    return np.array([(ndc[0] + 1.0) * 0.5 * width, (1.0 - ndc[1]) * 0.5 * height])


def mask_centroid(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    return np.array([float(cols.mean()), float(rows.mean())])
