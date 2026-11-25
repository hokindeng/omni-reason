"""Reference-conditioned robot skeleton construction for Task 283."""

from .geometry import (
    ProjectionResult,
    composite_reference_on_rgb,
    franka_skeleton_frames,
    overlay_skeleton,
    pose_xyz_euler_matrix,
    project_base_points,
    render_skeleton_frame,
)
from .pipeline import TaskPipeline

__all__ = [
    "ProjectionResult",
    "composite_reference_on_rgb",
    "franka_skeleton_frames",
    "overlay_skeleton",
    "pose_xyz_euler_matrix",
    "project_base_points",
    "render_skeleton_frame",
    "TaskPipeline",
]
