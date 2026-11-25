"""Frozen three-source Task 544 contract and stage-safe paths."""

from pathlib import Path

TASK_ID = "Task_544"
TASK_NAME = "uncropped_full_frame_video_stabilization"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"

REGION = "us-east-2"
BUCKET = "__OMNI_TV2V_BUCKET__"

DEEPSTAB_DATASET = "DeepStab"
DEEPSTAB_RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_15_video_element_editing/DeepStab/data.zip"
)
DEEPSTAB_VERSION_ID = "YoQTEOZBhNGR9iudKIJ8UUH_3KlqAahN"
DEEPSTAB_BYTES = 11_204_423_892
DEEPSTAB_ETAG = "93245ebf1726d152a816905dd757f684-1336"

BIT_DATASET = "BIT_StabFR"
BIT_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_70_video_stabilization/BIT_StabFR/archives"
)
BIT_CATEGORIES = (
    "climbing",
    "crowd",
    "dark",
    "driving",
    "largeParallax",
    "nearRange",
    "riding",
    "running",
    "walking",
)
BIT_ARCHIVE_COUNT = 45
BIT_ARCHIVE_BYTES = 632_909_900
BIT_FOV_SAMPLE_FRAMES = 9
BIT_FOV_MIN_VALID_FRAMES = 5
BIT_TARGET_UNCOVERED_MEDIAN_MAX = 0.50
BIT_FOV_EXPECTED_EXCLUSIONS = (
    "BIT/dark4@324",
)
BIT_SOURCE_PAIR_EXCLUSIONS = (
    "BIT/running2",
)
BIT_SOURCE_PAIR_EXPECTED_EXCLUSIONS = (
    "BIT/running2@0",
    "BIT/running2@81",
    "BIT/running2@162",
    "BIT/running2@243",
)
BIT_EXPECTED_EXCLUSIONS = (
    *BIT_FOV_EXPECTED_EXCLUSIONS,
    *BIT_SOURCE_PAIR_EXPECTED_EXCLUSIONS,
)

MOTIONSTAB_DATASET = "MotionStab_ICCV2023"
MOTIONSTAB_RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_70_video_stabilization/"
    "MotionStab_ICCV2023/release/MotionStab.zip"
)
MOTIONSTAB_BYTES = 6_513_404_692
MOTIONSTAB_ETAG = "7ade0227c4ef436e9e4571b69af05ec0-777"
MOTIONSTAB_SHA256 = "ab316c2c1cf1c45a52ebae7ad90dd5e215e7468c40c38a8a2e4bd8ca353ff099"
MOTIONSTAB_CATEGORIES = ("Crowd", "Parallax", "QuickRotation", "Regular", "Zooming")
MOTIONSTAB_RETAINED_AREA_MIN = 0.80

SOURCE_ORDER = (DEEPSTAB_DATASET, BIT_DATASET, MOTIONSTAB_DATASET)
SOURCE_EXPECTATIONS = {
    DEEPSTAB_DATASET: {
        "pairs": 23,
        "eligible_frames": 10_636,
        "samples": 121,
        "tail_frames": 835,
    },
    BIT_DATASET: {
        "pairs": 45,
        "eligible_frames": 21_162,
        "raw_complete_windows": 249,
        "samples": 244,
        "tail_frames": 993,
        "excluded_samples": 5,
        "excluded_frames": 405,
        "excluded_references": BIT_EXPECTED_EXCLUSIONS,
        "fov_metric_excluded_samples": 1,
        "fov_excluded_references": BIT_FOV_EXPECTED_EXCLUSIONS,
        "source_pair_excluded_samples": 4,
        "source_pair_excluded_references": BIT_SOURCE_PAIR_EXPECTED_EXCLUSIONS,
    },
    MOTIONSTAB_DATASET: {
        "pairs": 220,
        "eligible_frames": 85_466,
        "samples": 938,
        "tail_frames": 9_488,
        "stable_groups": 110,
        "unique_target_windows": 469,
    },
}
EXPECTED_TOTAL_PAIRS = 288
EXPECTED_TOTAL_SAMPLES = 1_303

WINDOW_FRAMES = 81
STRIDE_FRAMES = 81
FPS = 30
WIDTH = 640
HEIGHT = 360
CODEC = "h264"
PIXEL_FORMAT = "yuv420p"
CRF = 18
PRESET = "medium"
FFMPEG_VERSION = "9.0.1"
PIPELINE_VERSION = "0.1.0"
ALIGNMENT_MEDIAN_ORB_INLIERS_MIN = 8

SPLIT_SEED = "task544-uncropped-full-frame-video-stabilization-split-v1"
SPLIT_THRESHOLDS = (("train", 80), ("validation", 90), ("test", 100))

VALIDATION_S3_URI = "s3://__OMNI_TV2V_BUCKET__/validation/Task_544_uncropped_full_frame_video_stabilization"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_544_uncropped_full_frame_video_stabilization"
LOCAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/local/Task_544_uncropped_full_frame_video_stabilization")
VALIDATION_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/validation/Task_544_uncropped_full_frame_video_stabilization")
FINAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/final/taxonomy/Task_544_uncropped_full_frame_video_stabilization")
SOURCE_CACHE_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/cache/Task_544_uncropped_full_frame_video_stabilization")

CROP_RATIO = 0.0
CANVAS_POLICY = "input_resolution_preserved"
BOUNDARY_POLICY = "temporal_fusion_then_generation_for_unseen_regions"

PROMPT = (
    "Stabilize the input video without cropping: remove unintended high-frequency camera "
    "shake while preserving intentional camera motion, the complete original field of view, "
    "scene content, subject motion, timing, and visual appearance. Fill exposed boundaries "
    "from temporally visible content when possible and use temporal completion only for regions "
    "never observed; keep the output canvas, resolution, frame count, frame rate, duration, "
    "and playback speed unchanged."
)
