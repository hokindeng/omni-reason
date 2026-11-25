"""Frozen Task_307 task, rendering, and upstream provenance constants."""

from __future__ import annotations

from collections import OrderedDict


TASK_ID = "Task_307"
TASK_NAME = "point_trajectory_tracking_visualization"
PIPELINE_NAME = "task307-kubric-point-trajectories"
PIPELINE_VERSION = "0.2.0"
PROMPT = (
    "Track the query points marked at the beginning of the video through the whole clip. "
    "Draw each point as a solid colored dot with a fading trail while it is visible, switch "
    "it to a hollow circle at its true position while it is occluded, and keep each point's "
    "color constant so its identity never changes. Keep everything else in the video unchanged."
)

KUBRIC_REPOSITORY = "https://github.com/google-research/kubric.git"
KUBRIC_COMMIT = "95aff56981844efaf2f3fc0bd419d25d661f0a93"
TAPNET_REPOSITORY = "https://github.com/google-deepmind/tapnet.git"
TAPNET_COMMIT = "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9"
KUBRUNTU_IMAGE = (
    "kubricdockerhub/kubruntu@"
    "sha256:a4152c8066ffbd7bd303e4ea79c3ce250f190368cb07479fb6763308f165a17f"
)
CANONICAL_DERIVED_IMAGE = (
    "sha256:aef1664e0414b06c8e1adc7095e9a51705ad74678843a19a101cfa402611ad48"
)
BLENDER_VERSION = "2.93.4 Release Candidate"

WIDTH = 192
HEIGHT = 192
FPS = 8
NUM_FRAMES = 24
QUERY_FRAMES = 5
NUM_QUERY_POINTS = 8
TRAIL_LENGTH = 6
DOT_RADIUS = 5
TRAIL_RADIUS = 2
HOLLOW_RADIUS = 6
HOLLOW_STROKE = 2
GRID_STRIDE = 8
GRID_MARGIN = 8
REQUIRED_REAPPEARING_TRACKS = 2
MIN_MARKER_CENTER_SEPARATION = 14.0
CODEC_SUPPORT_EXPANSION = 16
DECODED_OUTSIDE_MEAN_ABS_TOLERANCE = 1.5
DECODED_OUTSIDE_P99_ABS_TOLERANCE = 6.0
DECODED_MARKER_COLOR_L1_TOLERANCE = 90
SEED_OFFSET = 307_000_000
EXPECTED_FULL_SAMPLES = 10_000
MAX_CYCLES_SEED = 2_147_483_647

POINT_COLORS = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
)


def candidate_seed(candidate_index: int) -> int:
    if not 0 <= candidate_index < EXPECTED_FULL_SAMPLES:
        raise ValueError(
            "candidate_index must be inside the frozen release range "
            f"0..{EXPECTED_FULL_SAMPLES - 1}"
        )
    seed = SEED_OFFSET + candidate_index
    if seed > MAX_CYCLES_SEED:
        raise ValueError("candidate seed exceeds the pinned Blender Cycles limit")
    return seed


def candidate_id(candidate_index: int) -> str:
    return f"kubric-seed-{candidate_seed(candidate_index):012d}"


def sample_id(candidate_index: int) -> str:
    candidate_seed(candidate_index)
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def canonical_configuration() -> OrderedDict[str, object]:
    """Return the stable sample-varying scene/overlay configuration."""
    return OrderedDict(
        [
            ("width", WIDTH),
            ("height", HEIGHT),
            ("fps", FPS),
            ("num_frames", NUM_FRAMES),
            ("query_frames", QUERY_FRAMES),
            ("num_query_points", NUM_QUERY_POINTS),
            ("trail_length", TRAIL_LENGTH),
            ("overlay_layer_order", "all-visible-trails-then-all-current-markers"),
            ("dot_radius", DOT_RADIUS),
            ("trail_radius", TRAIL_RADIUS),
            ("hollow_radius", HOLLOW_RADIUS),
            ("hollow_stroke", HOLLOW_STROKE),
            ("grid_stride", GRID_STRIDE),
            ("grid_margin", GRID_MARGIN),
            ("required_reappearing_tracks", REQUIRED_REAPPEARING_TRACKS),
            ("minimum_marker_center_separation", MIN_MARKER_CENTER_SEPARATION),
            ("gt_coordinate_quantization", "floor-subpixel-plus-0.5-to-pixel-center"),
            ("codec_support_expansion", CODEC_SUPPORT_EXPANSION),
            ("decoded_outside_mean_abs_tolerance", DECODED_OUTSIDE_MEAN_ABS_TOLERANCE),
            ("decoded_outside_p99_abs_tolerance", DECODED_OUTSIDE_P99_ABS_TOLERANCE),
            ("decoded_marker_color_l1_tolerance", DECODED_MARKER_COLOR_L1_TOLERANCE),
            ("point_colors_rgb", [list(color) for color in POINT_COLORS]),
            (
                "coordinate_system",
                OrderedDict(
                    [
                        ("handedness", "right-handed"),
                        ("up_axis", "z"),
                        ("world_units", "meters"),
                        ("quaternion_order", "wxyz"),
                        ("object_origin", "geometric-center"),
                    ]
                ),
            ),
            (
                "camera",
                OrderedDict(
                    [
                        ("position_xyz", [0.0, 0.0, 7.2]),
                        ("look_at_xyz", [0.0, 0.0, 0.0]),
                        ("focal_length_mm", 48.0),
                        ("sensor_width_mm", 36.0),
                        ("pixel_aspect", [1, 1]),
                    ]
                ),
            ),
            ("world_background_rgb", [0.035, 0.045, 0.065]),
            (
                "background_floor",
                OrderedDict(
                    [
                        ("scale_xyz", [2.2, 2.2, 0.08]),
                        ("position_xyz", [0.0, 0.0, -0.28]),
                        ("material_rgb", [0.08, 0.10, 0.15]),
                    ]
                ),
            ),
            (
                "motion_model",
                "per-frame-linear-position-normalized-quaternion-keyframes",
            ),
            ("renderer", "blender_cycles_cpu"),
            ("samples_per_pixel", 1),
            ("render_threads", 1),
            ("adaptive_sampling", False),
            ("denoising", False),
            ("motion_blur", 0.0),
            ("view_transform", "Standard"),
            ("view_look", "Medium High Contrast"),
            ("exposure", 0.0),
            ("gamma", 1.0),
            ("codec", "libx264_yuv420p_crf10_all_intra"),
        ]
    )
