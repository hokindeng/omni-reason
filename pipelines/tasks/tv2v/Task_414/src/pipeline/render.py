from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat

from .config import AXIS_COLORS, BBOX_TOLERANCE, CUBOID_EDGES, OBJECT_COLORS, POSE_CONDITION_MAX, POSE_DETERMINANT_MAX, POSE_DETERMINANT_MIN
from .source import SourceError, sha256_file


def parse_bbox(path: Path) -> tuple[list[str], np.ndarray]:
    labels: list[str] = []
    rows: list[list[float]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        try:
            values = [float(value) for value in fields]
            label = "object"
        except ValueError:
            label = fields[0]
            values = [float(value) for value in fields[1:]]
        if len(values) != 8:
            raise SourceError("MAT_KEYPOINT_BLOCK_MISMATCH", f"unexpected bbox TXT row: {raw_line!r}")
        labels.append(label)
        rows.append(values)
    return labels, np.asarray(rows, dtype=np.float64)


def project(intrinsic: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    uvw = (intrinsic @ xyz.T).T
    result = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(uvw).all(axis=1) & (uvw[:, 2] > 1e-8)
    result[valid] = uvw[valid, :2] / uvw[valid, 2:3]
    return result


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = mask.copy()
    for y_offset, x_offset in ((0, 1), (1, 0), (1, 2), (2, 1)):
        interior &= padded[y_offset:y_offset + mask.shape[0], x_offset:x_offset + mask.shape[1]]
    return mask & ~interior


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> None:
    if mask.shape != rgb.shape[:2]:
        raise SourceError("MASK_GEOMETRY_MISMATCH", f"mask {mask.shape} vs event frame {rgb.shape[:2]}")
    region = mask > 0
    if not np.any(region):
        return
    color_array = np.asarray(color, dtype=np.float32)
    rgb[region] = np.rint(rgb[region].astype(np.float32) * 0.70 + color_array * 0.30).astype(np.uint8)
    rgb[mask_boundary(region)] = color_array.astype(np.uint8)


def validate_pose_block(block: np.ndarray, *, sequence: str, frame: int, object_index: int) -> dict[str, float]:
    if not np.isfinite(block).all() or not np.allclose(block[3], [0, 0, 0, 1], atol=1e-5):
        raise SourceError("POSE_COORDINATE_INVALID", f"{sequence}/{frame:04d} object {object_index + 1}: invalid homogeneous pose")
    rotation = block[:3, :3]
    determinant = float(np.linalg.det(rotation))
    condition_number = float(np.linalg.cond(rotation))
    camera_z = float(block[2, 3])
    if determinant < POSE_DETERMINANT_MIN or determinant > POSE_DETERMINANT_MAX or condition_number > POSE_CONDITION_MAX or camera_z <= 1e-8:
        raise SourceError("POSE_COORDINATE_INVALID", f"{sequence}/{frame:04d} object {object_index + 1}: degenerate or non-visible publisher pose")
    return {
        "determinant": determinant,
        "condition_number": condition_number,
        "orthogonality_max_abs_error": float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
        "camera_z": camera_z,
    }


def render_frame(sequence_dir: Path, sequence: str, frame: int, object_count: int, output: Path) -> dict[str, Any]:
    prefix = f"{frame:04d}"
    event_path = sequence_dir / f"{prefix}_event_image.png"
    event = np.asarray(Image.open(event_path).convert("L"))
    rgb = np.repeat(event[:, :, None], 3, axis=2)
    mask_paths = ([sequence_dir / f"{prefix}_mask_image.png"] if object_count == 1 else [sequence_dir / f"{prefix}_mask_image_obj{index}.png" for index in range(1, object_count + 1)])
    mask_hashes: list[str] = []
    mask_areas: list[int] = []
    for index, mask_path in enumerate(mask_paths):
        if not mask_path.is_file():
            raise SourceError("MASK_OBJECT_COUNT_MISMATCH", f"missing stable mask identity {mask_path.name}")
        mask = np.asarray(Image.open(mask_path).convert("L"))
        overlay_mask(rgb, mask, OBJECT_COLORS[index % len(OBJECT_COLORS)])
        mask_hashes.append(sha256_file(mask_path))
        mask_areas.append(int(np.count_nonzero(mask)))

    mat_path = sequence_dir / f"{prefix}_data.mat"
    annotations = loadmat(mat_path, variable_names=["intrinsicMatrix", "keypointprojections", "pose", "cls_index"])
    intrinsic = np.asarray(annotations.get("intrinsicMatrix"), dtype=np.float64)
    keypoints = np.asarray(annotations.get("keypointprojections"), dtype=np.float64)
    poses = np.asarray(annotations.get("pose"), dtype=np.float64)
    class_indices = np.asarray(annotations.get("cls_index")).reshape(-1)
    if intrinsic.shape != (3, 3):
        raise SourceError("POSE_COORDINATE_INVALID", f"{sequence}/{prefix}: intrinsicMatrix shape {intrinsic.shape}")
    if keypoints.shape != (8, 5 * object_count):
        raise SourceError("MAT_KEYPOINT_BLOCK_MISMATCH", f"{sequence}/{prefix}: keypointprojections shape {keypoints.shape}")
    if poses.shape != (4, 4 * object_count):
        raise SourceError("MAT_POSE_BLOCK_MISMATCH", f"{sequence}/{prefix}: pose shape {poses.shape}")
    if class_indices.size != object_count:
        raise SourceError("MAT_CLASS_IDENTITY_MISMATCH", f"{sequence}/{prefix}: cls_index count {class_indices.size}")
    labels, bbox_rows = parse_bbox(sequence_dir / f"{prefix}_bbox.txt")
    if bbox_rows.shape != (object_count, 8) or len(labels) != object_count:
        raise SourceError("MAT_KEYPOINT_BLOCK_MISMATCH", f"{sequence}/{prefix}: TXT/MAT object count mismatch")

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    bbox_records: list[dict[str, Any]] = []
    pose_hashes: list[str] = []
    pose_diagnostics: list[dict[str, float]] = []
    keypoint_hashes: list[str] = []
    for object_index in range(object_count):
        block = keypoints[:, object_index * 5:(object_index + 1) * 5]
        pose = poses[:, object_index * 4:(object_index + 1) * 4]
        pose_diagnostics.append(validate_pose_block(pose, sequence=sequence, frame=frame, object_index=object_index))
        uv = block[:, :2]
        error = float(np.max(np.abs(uv[:4].reshape(-1) - bbox_rows[object_index])))
        duplicates_third = bool(object_index >= 3 and np.allclose(bbox_rows[object_index], bbox_rows[2], atol=1e-12))
        independent_mat = bool(object_index < 3 or not np.allclose(block, keypoints[:, 10:15], atol=1e-12))
        bbox_records.append({
            "object_index": object_index + 1,
            "max_abs_error": error,
            "within_tolerance": error <= BBOX_TOLERANCE,
            "duplicates_third_txt_row": duplicates_third,
            "independent_mat_block": independent_mat,
            "truth_source": "publisher MAT keypointprojections",
        })
        keypoint_hashes.append(hashlib.sha256(np.ascontiguousarray(block).tobytes()).hexdigest())
        pose_hashes.append(hashlib.sha256(np.ascontiguousarray(pose).tobytes()).hexdigest())
        color = OBJECT_COLORS[object_index % len(OBJECT_COLORS)]
        for start, end in CUBOID_EDGES:
            if np.isfinite(uv[[start, end]]).all():
                draw.line([tuple(uv[start]), tuple(uv[end])], fill=color, width=2)
        rotation = pose[:3, :3]
        origin = pose[:3, 3]
        xyz = block[:, 2:5]
        edge_lengths = [np.linalg.norm(xyz[start] - xyz[end]) for start, end in CUBOID_EDGES]
        axis_length = float(np.clip(np.median(edge_lengths) * 0.55, 0.025, 0.080))
        axis_points = np.vstack([origin, *(origin + rotation[:, axis] * axis_length for axis in range(3))])
        axis_uv = project(intrinsic, axis_points)
        if np.isfinite(axis_uv[0]).all():
            for axis in range(3):
                if np.isfinite(axis_uv[axis + 1]).all():
                    draw.line([tuple(axis_uv[0]), tuple(axis_uv[axis + 1])], fill=AXIS_COLORS[axis], width=3)
            draw.ellipse([axis_uv[0, 0] - 3, axis_uv[0, 1] - 3, axis_uv[0, 0] + 3, axis_uv[0, 1] + 3], fill=(255, 255, 255), outline=(0, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=False)
    return {
        "frame_id": frame,
        "event_sha256": sha256_file(event_path),
        "mat_sha256": sha256_file(mat_path),
        "mask_sha256_by_object": mask_hashes,
        "mask_area_by_object": mask_areas,
        "class_indices": [int(value) for value in class_indices],
        "keypoint_block_sha256": keypoint_hashes,
        "pose_block_sha256": pose_hashes,
        "pose_diagnostics_by_object": pose_diagnostics,
        "bbox_txt_comparison": bbox_records,
    }
