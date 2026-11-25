"""Official-DROID Franka kinematics and calibrated skeleton projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from . import config


@dataclass(frozen=True)
class KinematicFrame:
    names: tuple[str, ...]
    points_base_m: np.ndarray
    end_effector_matrix_base: np.ndarray


@dataclass(frozen=True)
class ProjectionResult:
    pixels_xy: np.ndarray
    depth_m: np.ndarray
    finite: np.ndarray


def _transform(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quaternion_wxyz: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = position
    if quaternion_wxyz is not None:
        w, x, y, z = quaternion_wxyz
        matrix[:3, :3] = Rotation.from_quat((x, y, z, w)).as_matrix()
    return matrix


def _joint_rotation_z(angle_radians: float) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler("z", angle_radians).as_matrix()
    return matrix


# Exact nested body transforms from the official DROID
# droid/robot_ik/franka/{fr3,panda}.xml models.
_BODY_TRANSFORMS = (
    _transform((0.0, 0.0, 0.333)),
    _transform(quaternion_wxyz=(0.707107, -0.707107, 0.0, 0.0)),
    _transform((0.0, -0.316, 0.0), (0.707107, 0.707107, 0.0, 0.0)),
    _transform((0.0825, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0)),
    _transform((-0.0825, 0.384, 0.0), (0.707107, -0.707107, 0.0, 0.0)),
    _transform(quaternion_wxyz=(0.707107, 0.707107, 0.0, 0.0)),
    _transform((0.088, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0)),
)
_HAND_OFFSET = _transform((0.0, 0.0, 0.107))

# Link-local inertial centers from the official DROID Panda MuJoCo model at
# droid-dataset/droid@33ae6a67274f36d2e29525b86f23a56616ef43a7.
# Consecutive joint origins are a poor drawing skeleton for Panda: two pairs
# coincide and the 0.0825/0.088 m offsets create short sideways stubs. Physical
# link centers instead keep the sparse chain on the visible robot bodies.
_LINK_CENTER_OFFSETS_M = (
    np.asarray((0.003875, 0.002081, -0.04762), dtype=np.float64),
    np.asarray((-0.003141, -0.02872, 0.003495), dtype=np.float64),
    np.asarray((0.027518, 0.039252, -0.066502), dtype=np.float64),
    np.asarray((-0.05317, 0.104419, 0.027454), dtype=np.float64),
    np.asarray((0.011953, 0.041065, -0.038437), dtype=np.float64),
    np.asarray((0.060149, -0.014117, -0.010517), dtype=np.float64),
    np.asarray((0.010517, -0.004252, 0.061597), dtype=np.float64),
)
_HAND_CENTER_OFFSET_M = np.asarray((-0.01, 0.0, 0.03), dtype=np.float64)
_HAND_MESH_ROTATION = _transform(
    quaternion_wxyz=(
        float(np.cos(np.pi / 8.0)),
        0.0,
        0.0,
        float(-np.sin(np.pi / 8.0)),
    )
)


def _transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    return (transform @ np.concatenate((point, np.ones(1, dtype=np.float64))))[:3]


def franka_skeleton_frames(joint_positions: np.ndarray) -> KinematicFrame:
    """Return base sentinel plus seven link centers and the hand center."""
    joints = np.asarray(joint_positions, dtype=np.float64)
    if joints.shape != (7,):
        raise ValueError("Franka joint_positions must have shape (7,)")
    if not np.all(np.isfinite(joints)):
        raise ValueError("Franka joint_positions must be finite")

    current = np.eye(4, dtype=np.float64)
    points = [current[:3, 3].copy()]
    names = ["panda_link0"]
    for index, (body, angle) in enumerate(zip(_BODY_TRANSFORMS, joints), start=1):
        current = current @ body @ _joint_rotation_z(float(angle))
        points.append(_transform_point(current, _LINK_CENTER_OFFSETS_M[index - 1]))
        names.append(f"panda_link{index}_center")
    end_effector = current @ _HAND_OFFSET
    hand = end_effector @ _HAND_MESH_ROTATION
    points.append(_transform_point(hand, _HAND_CENTER_OFFSET_M))
    names.append("panda_hand_center")
    return KinematicFrame(tuple(names), np.asarray(points), end_effector)


def pose_xyz_euler_matrix(pose_xyz_euler: np.ndarray) -> np.ndarray:
    """Convert DROID XYZ metres + intrinsic XYZ Euler radians to a matrix."""
    pose = np.asarray(pose_xyz_euler, dtype=np.float64)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("DROID pose must be a finite shape-(6,) XYZ+Euler row")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def project_base_points(
    points_base_m: np.ndarray,
    camera_to_base_xyz_euler: np.ndarray,
    intrinsic_matrix: np.ndarray,
) -> ProjectionResult:
    """Project base-frame points using DROID's camera-to-base pose convention."""
    points = np.asarray(points_base_m, dtype=np.float64)
    intrinsics = np.asarray(intrinsic_matrix, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_base_m must have shape (N, 3)")
    if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("intrinsic_matrix must be a finite shape-(3, 3) matrix")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("camera focal lengths must be positive")

    camera_to_base = pose_xyz_euler_matrix(camera_to_base_xyz_euler)
    base_to_camera = np.linalg.inv(camera_to_base)
    homogeneous = np.concatenate(
        (points, np.ones((len(points), 1), dtype=np.float64)), axis=1
    )
    camera = (base_to_camera @ homogeneous.T).T[:, :3]
    depth = camera[:, 2]
    finite = np.all(np.isfinite(camera), axis=1) & (depth > 1e-6)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    projected = (intrinsics @ camera[finite].T).T
    pixels[finite] = projected[:, :2] / projected[:, 2:3]
    return ProjectionResult(pixels, depth, finite)


def _inside(point: np.ndarray, width: int, height: int) -> bool:
    return bool(0 <= point[0] < width and 0 <= point[1] < height)


def _visible_geometry(
    projection: ProjectionResult, width: int, height: int
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], set[int], float]:
    if len(projection.pixels_xy) != 9:
        raise ValueError("Task 283 requires nine projected base/link points")
    if width < 1 or height < 1:
        raise ValueError("image geometry must be positive")
    candidate_segments = []
    for index in config.SKELETON_SEGMENT_INDICES:
        if not (projection.finite[index] and projection.finite[index + 1]):
            continue
        start = projection.pixels_xy[index]
        end = projection.pixels_xy[index + 1]
        # Do not turn a partly off-screen 3D link into a long 2D line from the
        # image boundary. Such clipped rays were the Owner-observed background
        # protrusions in Gate B samples 2, 4, 7, and 8.
        if not (_inside(start, width, height) and _inside(end, width, height)):
            continue
        candidate_segments.append((index, start, end))

    # A skipped middle link must not leave a detached coloured fragment on the
    # opposite side of the image. Keep one deterministic longest contiguous
    # component; ties prefer greater projected coverage, then the lower index.
    runs: list[list[tuple[int, np.ndarray, np.ndarray]]] = []
    for segment in candidate_segments:
        if not runs or segment[0] != runs[-1][-1][0] + 1:
            runs.append([])
        runs[-1].append(segment)
    segments = max(
        runs,
        key=lambda run: (
            len(run),
            sum(float(np.linalg.norm(end - start)) for _, start, end in run),
            -run[0][0],
        ),
        default=[],
    )
    visible_joints: set[int] = set()
    projected_length = 0.0
    for index, start, end in segments:
        projected_length += float(np.linalg.norm(end - start))
        visible_joints.add(index)
        visible_joints.add(index + 1)
    return segments, visible_joints, projected_length


def projection_visibility_facts(
    projection: ProjectionResult, width: int, height: int
) -> dict[str, float | int]:
    """Compute the exact overlay visibility facts without allocating an image."""
    segments, visible_joints, projected_length = _visible_geometry(
        projection, width, height
    )
    return {
        "visible_segments": len(segments),
        "visible_joints": len(visible_joints),
        "projected_length_px": round(projected_length, 6),
    }


def render_skeleton_frame(
    projection: ProjectionResult,
    *,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Render the complete model-visible skeleton on a white Reference frame."""
    scale = max(1.0, height / 720.0)
    line_width = max(2, round(config.LINE_WIDTH_AT_720P * scale))
    outline_width = max(1, round(config.OUTLINE_WIDTH_AT_720P * scale))
    joint_radius = max(2, round(config.JOINT_RADIUS_AT_720P * scale))

    reference = Image.new("RGB", (width, height), config.BACKGROUND_RGB)
    draw = ImageDraw.Draw(reference)
    segments, visible_joints, projected_length = _visible_geometry(
        projection, width, height
    )

    for index, start, end in segments:
        colour = config.LINK_RGB[index - 1]
        xy = (tuple(start), tuple(end))
        draw.line(xy, fill=(15, 23, 42), width=line_width + 2 * outline_width)
        draw.line(xy, fill=colour, width=line_width)

    for index in sorted(visible_joints):
        point = projection.pixels_xy[index]
        x, y = float(point[0]), float(point[1])
        colour = config.LINK_RGB[min(max(index - 1, 0), len(config.LINK_RGB) - 1)]
        draw.ellipse(
            (x - joint_radius, y - joint_radius, x + joint_radius, y + joint_radius),
            fill=colour,
            outline=(248, 250, 252),
            width=outline_width,
        )

    facts: dict[str, float | int] = {
        "visible_segments": len(segments),
        "visible_joints": len(visible_joints),
        "projected_length_px": round(projected_length, 6),
    }
    return np.asarray(reference), facts


def composite_reference_on_rgb(
    rgb: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Copy every non-background Reference mark onto the corresponding RGB frame."""
    frame = np.asarray(rgb)
    rendered = np.asarray(reference)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 HxWx3 array")
    if rendered.shape != frame.shape or rendered.dtype != np.uint8:
        raise ValueError("Reference must be a uint8 frame aligned with Input")
    background = np.asarray(config.BACKGROUND_RGB, dtype=np.uint8)
    marks = np.any(rendered != background, axis=2)
    target = frame.copy()
    target[marks] = rendered[marks]
    return target


def overlay_skeleton(
    rgb: np.ndarray,
    projection: ProjectionResult,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Render the Reference first, then deterministically composite its marks."""
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 HxWx3 array")
    height, width = frame.shape[:2]
    reference, facts = render_skeleton_frame(
        projection, width=width, height=height
    )
    return composite_reference_on_rgb(frame, reference), facts
