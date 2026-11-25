"""Frozen Task 329 source and output contract."""

from __future__ import annotations

from dataclasses import dataclass

TASK_ID = "Task_329"
TASK_NAME = "sliding_friction_coefficient_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.3"
SOURCE_DATASET = "PhysVid-Friction (IDPP-Data)"
SOURCE_REVISION = "3fde32f5467c04c1479b69c043648ad967ef4283"
SOURCE_RELEASE_DIRECTORY = "video_zips/friction_absolute"
UPSTREAM_CODE_REVISION = "62c2eb97010c401f8ef29736904f12ae5d3f899d"

RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_329_sliding_friction_coefficient_visualization_data-pipeline/"
)
FINAL_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_329_sliding_friction_coefficient_visualization/"
)


@dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    split: str
    kind: str
    size: int
    sha256: str
    member_count: int
    rgb_count: int
    red2_count: int
    metadata_count: int
    position_count: int
    edge_count: int
    eligible_count: int
    label_count: int = 0


ARCHIVES = (
    ArchiveSpec(
        "4.29_friction_synthetic_train.zip", "synthetic_train", "synthetic",
        9_994_013_853, "b64ff6227e7f3f8feac4635aa48eccab330237ef4d55c117ee1ad5a95dc546c2",
        47_233, 9_998, 9_998, 9_998, 9_998, 7_237, 7_237,
    ),
    ArchiveSpec(
        "4.29_friction_synthetic_test1.zip", "synthetic_test1", "synthetic",
        5_514_471_558, "335a690c89f875348421f0b882e8d120813c39b1b7d6ce4cad69ba986b006a81",
        11_544, 2_000, 2_000, 2_000, 2_000, 1_509, 1_509,
    ),
    ArchiveSpec(
        "4.29_friction_synthetic_test2.zip", "synthetic_test2", "synthetic",
        6_244_114_794, "f61c87f04abde4eef67d2534208e3d3d273e43f21dff4f912f1becfeb1cd8bdc",
        11_876, 2_000, 2_000, 2_000, 2_000, 1_843, 1_843,
    ),
    ArchiveSpec(
        "7.18_friction_test3_rgb_seg_videos_152frames_abs_train.zip",
        "real_train", "real", 114_222_963,
        "40d01c59949dbff0c81abfc79b58a97b2b79a4ad2cae09871279e6b72ef1f6b4",
        33, 16, 16, 1, 0, 0, 16, 105,
    ),
    ArchiveSpec(
        "7.18_friction_test3_rgb_seg_videos_152frames_abs_test.zip",
        "real_test", "real", 196_093_444,
        "9a714e94cb57446f2810f5f7113bea48c51433a397a888264fd3361937dd3636",
        70, 36, 33, 1, 0, 0, 33, 105,
    ),
)

RAW_ARCHIVE_FILES = len(ARCHIVES)
RAW_ARCHIVE_BYTES = sum(item.size for item in ARCHIVES)
EXPECTED_SYNTHETIC_CANDIDATES = 10_589
EXPECTED_REAL_CANDIDATES = 49
EXPECTED_CANDIDATES = EXPECTED_SYNTHETIC_CANDIDATES + EXPECTED_REAL_CANDIDATES

OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
OUTPUT_FRAMES = 64
ENCODER_MACRO_BLOCK_SIZE = 1
DECODED_DIFFERENCE_CHANNEL_THRESHOLD = 16
DECODED_DIFFERENCE_MAX_FRACTION = 0.15
TRACKING_DIFFERENCE_THRESHOLD = 24
TRACKING_MIN_PIXELS = 9
TRACKING_MOTION_WINDOW = 9
TRACKING_SMOOTHING_PASSES = 3
VISUAL_DIRECTION_WINDOW = 7
MIN_VISUAL_ARROW_LENGTH = 16.0
ZERO_VECTOR_EPSILON = 1e-12
FRICTION_LEVELS = (
    (0.10, "low"),
    (0.25, "medium"),
    (0.50, "high"),
    (float("inf"), "very high"),
)

PROMPT = (
    "Preserve the input RGB scene, frame order, and motion timing. Uniformly sample exactly 64 "
    "frames over the complete source clip, preserve the first-to-last-frame duration, and render "
    "both videos at 640x360. Add to the target only: a cyan velocity arrow, a magenta acceleration "
    "arrow, and a compact panel showing speed, acceleration, and the paired friction-coefficient "
    "level. Keep every nonzero vector visible with a stable direction; "
    "use an explicit V0 or A0 marker only when the corresponding vector is exactly zero. Use the "
    "paired simulator positions "
    "for synthetic speed and acceleration in world units; use tracked image displacement for real "
    "clips and label those values as pixel-space estimates. Classify coefficient values as low "
    "below 0.10, medium from 0.10 to below 0.25, high from 0.25 to below 0.50, and very high from "
    "0.50 upward. Do not invent, remove, or restyle scene content outside the overlays."
)

# Frozen only after formal Validation visually confirms the selected source identities.
GATE_B_ORDINALS = (0, 7236, 7237, 8745, 8746, 10588, 10590, 10605, 10622, 10637)
