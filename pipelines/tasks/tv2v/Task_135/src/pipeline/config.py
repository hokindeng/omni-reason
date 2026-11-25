"""Frozen Task 135 inventory, quality, and generation constants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_135"
TASK_NAME = "low_light_video_enhancement"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.4.0"
WINDOW_FRAMES = 60
STRIDE_FRAMES = 60
EXPECTED_PREQUALITY_CANDIDATES = 700
EXPECTED_SDSD_CANDIDATES = 369
EXPECTED_DID_CANDIDATES = 331

# Both releases are ordered image sequences captured frame-by-frame, not timestamped video
# containers. A shared task-defined playback rate is therefore required; it is not described as
# publisher-native FPS.
PRESENTATION_FPS = 30
VIDEO_TRACK_TIMESCALE = 30_000
CANONICAL_CODEC = "h264"
CANONICAL_PIXEL_FORMAT = "yuv420p"
MAX_MEAN_ABSOLUTE_RGB_ERROR = 8.0
MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR = 12.0

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_135_low_light_video_enhancement_data-pipeline/"
)
SDSD_INDOOR_RAW_URI = f"{RAW_PREFIX}SDSD/indoor/indoor_png/"
SDSD_OUTDOOR_RAW_URI = f"{RAW_PREFIX}SDSD/outdoor/outdoor_png/"
DID_RAW_URI = f"{RAW_PREFIX}DID/DID_2k.zip"

PROMPT = (
    "Enhance this low-light video to normal exposure, recovering scene colors and details "
    "while suppressing noise and preserving the original scene content and motion."
)
PROMPT_BYTES = PROMPT.encode("ascii")

ALIGNMENT_GLOBAL_MAX_PX = 1.0
ALIGNMENT_LOCAL_MEDIAN_MAX_PX = 1.0
ALIGNMENT_LOCAL_P95_MAX_PX = 2.0
ALIGNMENT_MIN_TEXTURED_CELLS = 16
ALIGNMENT_REQUIRED_QUADRANTS = 4
ALIGNMENT_ANALYSIS_CENTRAL_FRACTION = 0.90
ALIGNMENT_ANALYSIS_MAX_DIMENSION = 960
ALIGNMENT_LOCAL_GRID_ROWS = 8
ALIGNMENT_LOCAL_GRID_COLUMNS = 8
ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN = 4.0
ALIGNMENT_PHASE_RESPONSE_MIN = 0.10

# Registration is calibrated on a bounded analysis image and emits a shared central crop for both
# roles.  Identity is retained whenever the cropped publisher pair already passes all alignment
# thresholds.  A failed frame may use the homography only when it passes every safety boundary and
# the registered output then passes the unchanged alignment thresholds.
REGISTRATION_ANALYSIS_MAX_DIMENSION = 960
REGISTRATION_OUTPUT_CENTRAL_FRACTION = 0.90
REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS = (
    1.00,
    0.90,
    0.85,
    0.80,
    0.75,
    0.70,
)
REGISTRATION_FEATURE_COUNT = 4_000
REGISTRATION_FEATURE_RATIO_MAX = 0.75
REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX = 1.5
REGISTRATION_MIN_FEATURE_MATCHES = 24
REGISTRATION_MIN_HOMOGRAPHY_INLIERS = 16
REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION = 0.60
REGISTRATION_SIMILARITY_SCALE_MIN = 0.98
REGISTRATION_SIMILARITY_SCALE_MAX = 1.02
REGISTRATION_SIMILARITY_ROTATION_MAX_DEGREES = 1.5
REGISTRATION_TRANSLATION_PHASE_RESPONSE_MIN = 0.30
REGISTRATION_MIN_CROPPED_VALID_FRACTION = 1.0
REGISTRATION_MAX_P95_DIAGONAL_FRACTION = 0.15
REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION = 0.25

# Temporal alignment is measured from illumination-normalized inter-frame difference maps.  A
# candidate is accepted automatically when offset zero wins by the declared margin. A temporally
# indeterminate candidate may also pass machine quality when every one of its 60 ordinal frame
# pairs independently passes all unchanged decode, geometry, spatial, scene, and exposure rules;
# in that narrow case, the possible temporal alternatives are spatially equivalent for the task.
TEMPORAL_OFFSET_RADIUS = 3
TEMPORAL_ALLOW_STRICT_SPATIAL_EQUIVALENCE = True
# A determinate residual that remains after the frozen-radius correction may be audited once with
# a wider search.  The publisher-to-final cumulative shift must remain inside this source-verified
# bound; the final inventory is then remeasured again with the frozen radius above.
TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES = 12
TEMPORAL_ANALYSIS_MAX_DIMENSION = 320
TEMPORAL_DESCRIPTOR_MAX_DIMENSION = 160
TEMPORAL_MIN_TRANSITION_ENERGY = 0.004
TEMPORAL_MIN_INFORMATIVE_TRANSITIONS = 12
TEMPORAL_OFFSET_SCORE_MARGIN_MIN = 0.015

# A transition is a hard-cut candidate only when both its illumination-normalized pixel change
# and its HSV-histogram distance cross these absolute boundaries.  Matching cuts in both roles
# still mark a 60-frame window as mixed-scene; unmatched cuts additionally mark a cut mismatch.
TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN = 0.28
TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN = 0.55
TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES = 1

SDSD_CLIPPED_RGB_THRESHOLD = 250
SDSD_CLIPPED_RGB_MIN_FRACTION = 0.01
SDSD_CLIPPED_COMPONENT_MIN_FRACTION = 0.0025

# A paired Target must deliver a visible and temporally consistent exposure lift.  These common
# thresholds are intentionally far below the observed normal-light separation for every accepted
# source pair except the two pair14 windows that are effectively unchanged.  Mean luma uses
# OpenCV's full-range BT.601 grayscale conversion on the candidate's common output crop.
NORMAL_EXPOSURE_INPUT_LUMA_FLOOR = 1.0
NORMAL_EXPOSURE_MIN_LUMA_RATIO = 1.10
NORMAL_EXPOSURE_MIN_LUMA_GAIN = 3.0
NORMAL_EXPOSURE_MIN_PASSING_FRAME_FRACTION = 0.90

DID_REPOSITORY_COMMIT = "6a14908df2d789858bf79155a24d86bc73742dcc"
DID_TRAIN_LIST_URL = (
    "https://raw.githubusercontent.com/ciki000/DID/"
    f"{DID_REPOSITORY_COMMIT}/DID_dataset/train_list.txt"
)
DID_TEST_LIST_URL = (
    "https://raw.githubusercontent.com/ciki000/DID/"
    f"{DID_REPOSITORY_COMMIT}/DID_dataset/test_list.txt"
)
DID_TRAIN_LIST_SHA256 = (
    "e2053f68bb0d30475bfa0df0cc78bb57c347a99e4ffcdec9802c46d0fd73c6e4"
)
DID_TEST_LIST_SHA256 = (
    "25fcaec14713d806b9cbaf6e0e2ecea7699bb7122b622873fe7875c92019cf17"
)

SDSD_REPOSITORY_COMMIT = "07330bb0ac124d2d56f6e92908d650dde3f7f7c2"
SDSD_INDOOR_CONFIG_SHA256 = (
    "ced98cc773f32f3723b2596e25c94b9f0f3e4ff57df12e5319cf4392b7ea04d9"
)
SDSD_OUTDOOR_CONFIG_SHA256 = (
    "be00691e75b7ba328be9353282b4658c875b84256cb0cf0b6660a1f58dbbaafe"
)
SDSD_OFFICIAL_TEST_PAIRS = {
    "indoor": frozenset(
        {
            "pair13",
            "pair15",
            "pair21",
            "pair23",
            "pair31",
            "pair33",
            "pair50",
            "pair52",
            "pair58",
            "pair60",
            "pair68",
            "pair70",
        }
    ),
    "outdoor": frozenset(
        {
            "pair1",
            "pair5",
            "pair14",
            "pair36",
            "pair46",
            "pair48",
            "pair49",
            "pair60",
            "pair62",
            "pair63",
            "pair66",
            "pair75",
            "pair76",
        }
    ),
}


@dataclass(frozen=True)
class GenerationConfig:
    repository_root: Path
    sdsd_root: Path
    did_zip: Path | None
    did_s3_uri: str | None
    did_version_id: str | None
    did_expected_size: int | None
    inventories: tuple[Path, ...]
    quality_dispositions: Path
    output_root: Path
    expected_commit: str
    sample_indices: tuple[int, ...] | None = None
    num_samples: int | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = "us-east-1"
    workers: int = 1

    def validate(self) -> None:
        if not self.repository_root.is_dir():
            raise ValueError("repository_root must be an existing directory")
        if re.fullmatch(r"[0-9a-f]{40}", self.expected_commit) is None:
            raise ValueError(
                "expected_commit must be a full lowercase 40-character SHA"
            )
        if self.workers not in {1, 2}:
            raise ValueError("workers must be 1 or 2")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if self.sample_indices is not None:
            if not self.sample_indices:
                raise ValueError("sample_indices must not be empty")
            if len(set(self.sample_indices)) != len(self.sample_indices):
                raise ValueError("sample_indices must be unique")
            if min(self.sample_indices) < 0:
                raise ValueError("sample_indices must be nonnegative")
        if not self.sdsd_root.is_dir():
            raise ValueError(f"sdsd_root does not exist: {self.sdsd_root}")
        if (self.did_zip is None) == (self.did_s3_uri is None):
            raise ValueError("exactly one of did_zip or did_s3_uri is required")
        if self.did_zip is not None:
            if not self.did_zip.is_file():
                raise ValueError(f"did_zip does not exist: {self.did_zip}")
            if self.did_version_id is not None or self.did_expected_size is not None:
                raise ValueError(
                    "did_version_id and did_expected_size require did_s3_uri"
                )
        else:
            if not self.did_version_id:
                raise ValueError("did_version_id is required with did_s3_uri")
            if self.did_expected_size is None or self.did_expected_size < 1:
                raise ValueError(
                    "positive did_expected_size is required with did_s3_uri"
                )
        if len(self.inventories) != 2 or any(
            not path.is_file() for path in self.inventories
        ):
            raise ValueError("exactly two existing inventory files are required")
        if not self.quality_dispositions.is_file():
            raise ValueError("quality_dispositions must be an existing file")
        if self.s3_prefix is not None and not self.s3_prefix.endswith("/"):
            raise ValueError("s3_prefix must end with /")
