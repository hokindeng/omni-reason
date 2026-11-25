"""Frozen Task_450 identity, media, path, and renderer constants."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict

TASK_ID = "Task_450"
TASK_NAME = "objaverse_upper_hemisphere_to_full_sphere_orbit_completion"
PIPELINE_NAME = "task450-objaverse-full-sphere-pyrender"
PIPELINE_VERSION = "0.3.1"
PROMPT = (
    "Continue moving the camera to show the bottom of the object and inverted views."
)
SOURCE_DATASET = "Objaverse 1.0 CC-BY"
SOURCE_SPLIT = "full-cc-by-census-21e4e142"
DATASET_REVISION = "21e4e142159e2153706c23a3a02e55cec5591cea"

WIDTH = 256
HEIGHT = 256
FPS = 12
INPUT_FRAMES = 36
TARGET_FRAMES = 84
TRAJECTORY_VARIANTS = 8
EXPECTED_FULL_SAMPLES = 704_846
VERTICAL_FOV_DEGREES = 50.0
Z_NEAR = 0.05
Z_FAR = 20.0
NORMALIZED_MAX_EXTENT = 1.6
BACKGROUND_RGB = [18, 23, 32]
AMBIENT_LIGHT = [0.32, 0.32, 0.32]
MIN_OCCUPANCY = 0.01
MAX_OCCUPANCY = 0.82
RENDER_SEQUENCE_MAX_ATTEMPTS = 3
RENDER_SEQUENCE_REQUIRED_MATCHES = 2

TRAJECTORIES = (
    (55.0, -65.0, 1.50, 2.85, 0.00),
    (58.0, -68.0, 1.60, 2.95, 0.13),
    (62.0, -72.0, 1.75, 3.05, 0.27),
    (66.0, -75.0, 1.90, 3.15, 0.41),
    (68.0, -78.0, 2.05, 3.20, 0.56),
    (64.0, -74.0, 2.20, 3.10, 0.69),
    (60.0, -70.0, 1.85, 3.00, 0.82),
    (57.0, -67.0, 1.70, 2.90, 0.94),
)


def sample_id(candidate_index: int) -> str:
    validate_candidate_index(candidate_index)
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def validate_candidate_index(candidate_index: int) -> None:
    if not 0 <= candidate_index < EXPECTED_FULL_SAMPLES:
        raise ValueError(
            f"candidate_index must be in 0..{EXPECTED_FULL_SAMPLES - 1}"
        )


def trajectory_variant_for_uid(uid: str) -> int:
    """Assign one of eight paths without multiplying the object population."""
    if not isinstance(uid, str) or not uid:
        raise ValueError("uid must be a non-empty string")
    digest = hashlib.sha256(uid.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % TRAJECTORY_VARIANTS


def smoothstep(value: float) -> float:
    return value * value * (3.0 - 2.0 * value)


def trajectory_parameters(variant: int) -> OrderedDict[str, object]:
    if not 0 <= variant < TRAJECTORY_VARIANTS:
        raise ValueError("invalid trajectory variant")
    start_elevation, end_elevation, turns, radius, phase = TRAJECTORIES[variant]
    return OrderedDict(
        [
            ("variant", variant),
            ("start_elevation_degrees", start_elevation),
            ("end_elevation_degrees", end_elevation),
            ("azimuth_turns", turns),
            ("radius", radius),
            ("azimuth_phase_turns", phase),
            ("input_frames", INPUT_FRAMES),
            ("target_frames", TARGET_FRAMES),
            ("continuation_roll_degrees", 180.0),
        ]
    )


def frame_state(variant: int, frame_index: int) -> OrderedDict[str, float]:
    if not 0 <= frame_index < TARGET_FRAMES:
        raise ValueError("invalid frame index")
    params = trajectory_parameters(variant)
    progress = frame_index / (TARGET_FRAMES - 1)
    elevation = float(params["start_elevation_degrees"]) + progress * (
        float(params["end_elevation_degrees"])
        - float(params["start_elevation_degrees"])
    )
    azimuth = 2.0 * math.pi * (
        float(params["azimuth_phase_turns"])
        + float(params["azimuth_turns"]) * progress
    )
    if frame_index < INPUT_FRAMES:
        roll = 0.0
    else:
        continuation = (frame_index - (INPUT_FRAMES - 1)) / (
            TARGET_FRAMES - INPUT_FRAMES
        )
        roll = math.pi * smoothstep(continuation)
    return OrderedDict(
        [
            ("azimuth_radians", azimuth),
            ("elevation_radians", math.radians(elevation)),
            ("radius", float(params["radius"])),
            ("roll_radians", roll),
        ]
    )


def canonical_render_configuration() -> OrderedDict[str, object]:
    return OrderedDict(
        [
            ("width", WIDTH),
            ("height", HEIGHT),
            ("fps", FPS),
            ("input_frames", INPUT_FRAMES),
            ("target_frames", TARGET_FRAMES),
            ("vertical_fov_degrees", VERTICAL_FOV_DEGREES),
            ("z_near", Z_NEAR),
            ("z_far", Z_FAR),
            ("normalized_max_extent", NORMALIZED_MAX_EXTENT),
            ("source_coordinate_system", "right-handed-y-up-gltf"),
            ("world_coordinate_system", "right-handed-z-up"),
            (
                "source_y_up_to_world_z_up_matrix",
                [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            ),
            ("background_rgb", BACKGROUND_RGB),
            ("ambient_light_rgb", AMBIENT_LIGHT),
            ("renderer", "pyrender-0.1.45-opengl"),
            ("mesh_loader", "trimesh-4.8.3"),
            ("pyopengl", "3.1.10"),
            ("mesa_shader_cache", "disabled"),
            ("render_sequence_max_attempts", RENDER_SEQUENCE_MAX_ATTEMPTS),
            (
                "render_sequence_required_matches",
                RENDER_SEQUENCE_REQUIRED_MATCHES,
            ),
            ("render_attempt_process_isolation", "fresh-python-process"),
            ("object_motion", "none"),
            ("camera_model", "analytic-spherical-orbit-with-continuation-roll"),
            (
                "codec",
                (
                    "imageio-ffmpeg-0.6.0-bundled-platform-binary-"
                    "libx264-yuv420p-crf10-all-intra"
                ),
            ),
        ]
    )
