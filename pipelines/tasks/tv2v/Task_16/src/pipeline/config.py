"""Frozen Task 16 configuration approved at Gate A."""

from __future__ import annotations

from dataclasses import dataclass

TASK_ID = "Task_16"
TASK_NAME = "scene_novel_view_generation"
PIPELINE_NAME = "task-16-scene-novel-view-generation"
PIPELINE_VERSION = "1.0.3"
RAW_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_16_product_360_display/"
    "RealEstate10K/RealEstate10K.tar.gz"
)
FINAL_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_16_scene_novel_view_generation"
FPS = 10
HOLD_FRAMES = 10
OUTPUT_WIDTH = 640
CRF = 18
MAX_ALIGNMENT_ERROR_US = 50_000

PROMPT_TEMPLATE = (
    "Given this video of {n} ordered sparse observations from one real indoor camera traversal, "
    "generate the {f}-frame dense traversal between them at 10 fps. Preserve the same scene "
    "geometry, object identity, layout, materials, and lighting; do not add, remove, or move "
    "scene content. Only the sparse RGB video is provided—no camera poses or separate reference "
    "media are available."
)

EXCLUSION_CODES = frozenset(
    {
        "invalid_url",
        "malformed_pose_row",
        "non_increasing_raw_timestamp",
        "rows_below_20",
        "duration_below_2000000us",
        "f_not_greater_than_n",
        "target_index_collision",
        "sparse_index_collision",
        "source_unavailable",
        "source_id_mismatch",
        "decode_failed",
        "missing_frame_pts",
        "non_increasing_frame_pts",
        "timestamp_out_of_decoded_range",
        "timestamp_alignment_over_50000us",
        "target_frame_collision",
        "hard_cut",
        "blank_frame",
        "frozen_interval",
        "person_or_face",
        "license_plate",
        "address_or_house_number",
        "private_text_or_screen",
        "intimate_personal_material",
        "other_direct_identifier",
    }
)


@dataclass(frozen=True)
class QualityThresholds:
    """Deterministic, conservative candidate-interval quality thresholds."""

    blank_luma_mean_max: float = 8.0
    blank_luma_std_max: float = 3.0
    hard_cut_histogram_correlation_max: float = 0.20
    frozen_mean_abs_diff_max: float = 0.35
    frozen_fraction_min: float = 0.90


@dataclass(frozen=True)
class PrivacyThresholds:
    """Pinned detector thresholds; model identities are emitted in the run ledger."""

    person_hog_hit_threshold: float = 0.0
    face_scale_factor: float = 1.1
    face_min_neighbors: int = 5
    plate_scale_factor: float = 1.1
    plate_min_neighbors: int = 3
    ocr_confidence_min: float = 0.25
