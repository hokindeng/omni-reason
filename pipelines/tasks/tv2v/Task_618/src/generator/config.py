"""Frozen Task_618 candidate, camera, and media configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_618"
TASK_NAME = "calibrated_product_metric_dimension_visualization"
PIPELINE_NAME = "task618-analytic-product-measurement"
PIPELINE_VERSION = "0.1.0"

EXPECTED_FULL_SAMPLES = 1024
SEED_BASE = 618_000_000

PYTHON_VERSION = "3.12.11"
PILLOW_VERSION = "11.3.0"
IMAGEIO_FFMPEG_VERSION = "0.6.0"
FFMPEG_VERSION = "7.0.2-static"
FFMPEG_LINUX_AMD64_SHA256 = (
    "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
)
BASE_IMAGE = (
    "python:3.12.11-slim-bookworm@"
    "sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49"
)

WIDTH = 512
HEIGHT = 512
FPS = 12
NUM_FRAMES = 48
X264_CRF = 0
MIN_DECODED_PSNR_DB = 30.0
MAX_DECODED_OUTSIDE_MEAN_ABS = 0.75
PRESERVATION_MASK_DILATION = 31

MARKER_SIZE_CM = 5.0
MIN_VALID_MARKER_AREA_PX = 220.0
SEVERE_OCCLUSION_RATIO = 0.55
ORBIT_START_DEGREES = -68.0
ORBIT_END_DEGREES = 68.0

PROMPT = (
    "Using the visible 5 cm calibration marker, overlay a temporally stable 3D "
    "bounding box and width, depth, and height measurements in centimeters around "
    "the product. Preserve the product, camera motion, and timeline. On any frame "
    "where the marker is invalid or the product is severely occluded, show "
    "UNMEASURABLE instead of dimensions."
)

CANONICAL_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
LOCAL_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/local/Task_618_calibrated_product_metric_dimension_visualization"
)
VALIDATION_S3_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_618_calibrated_product_metric_dimension_visualization/runs"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_618_calibrated_product_metric_dimension_visualization/"
)


@dataclass(frozen=True)
class ProductProfile:
    key: str
    label: str
    width_cm: float
    depth_cm: float
    height_cm: float
    color: tuple[int, int, int]
    accent: tuple[int, int, int]


@dataclass(frozen=True)
class CameraProfile:
    key: str
    distance_cm: float
    elevation_degrees: float
    azimuth_degrees: float
    focal_px: float


@dataclass(frozen=True)
class SceneVariant:
    key: str
    reverse_orbit: bool
    orbit_offset_degrees: float
    marker_x_factor: float
    marker_gap_cm: float


PRODUCTS = (
    ProductProfile("tea_carton", "TEA", 14.0, 8.0, 22.0, (63, 137, 112), (236, 210, 119)),
    ProductProfile("shoe_box", "SHOES", 32.0, 20.0, 12.0, (156, 87, 73), (245, 221, 198)),
    ProductProfile("cereal_box", "CEREAL", 20.0, 7.0, 30.0, (222, 139, 55), (56, 84, 126)),
    ProductProfile("speaker_box", "SPEAKER", 16.0, 14.0, 20.0, (58, 71, 92), (79, 201, 204)),
    ProductProfile("skincare_box", "SKIN", 10.0, 7.0, 19.0, (192, 156, 181), (246, 234, 243)),
    ProductProfile("camera_box", "CAMERA", 22.0, 15.0, 16.0, (74, 89, 67), (203, 215, 145)),
    ProductProfile("toy_box", "TOY", 28.0, 12.0, 21.0, (68, 121, 182), (242, 181, 78)),
    ProductProfile("parcel_box", "PARCEL", 24.0, 16.0, 18.0, (151, 116, 78), (231, 218, 186)),
)

CAMERAS = (
    CameraProfile("near_low", 58.0, 23.0, -6.0, 590.0),
    CameraProfile("standard", 66.0, 31.0, 0.0, 620.0),
    CameraProfile("far_high", 76.0, 40.0, 7.0, 650.0),
    CameraProfile("wide_oblique", 68.0, 34.0, 13.0, 545.0),
)

SCENARIOS = (
    "measurable_clear",
    "marker_dropout",
    "product_severe_occlusion",
    "measurable_boundary",
)

VARIANTS = (
    SceneVariant("forward_a", False, -2.4, 0.32, 4.50),
    SceneVariant("forward_b", False, -0.8, 0.35, 4.80),
    SceneVariant("forward_c", False, 0.8, 0.38, 5.10),
    SceneVariant("forward_d", False, 2.4, 0.41, 5.40),
    SceneVariant("reverse_a", True, -2.4, 0.32, 4.50),
    SceneVariant("reverse_b", True, -0.8, 0.35, 4.80),
    SceneVariant("reverse_c", True, 0.8, 0.38, 5.10),
    SceneVariant("reverse_d", True, 2.4, 0.41, 5.40),
)


@dataclass(frozen=True)
class CandidateStratum:
    product: ProductProfile
    camera: CameraProfile
    scenario: str
    variant: SceneVariant


def candidate_seed(candidate_index: int) -> int:
    if not 0 <= candidate_index < EXPECTED_FULL_SAMPLES:
        raise ValueError(f"candidate index must be in 0..{EXPECTED_FULL_SAMPLES - 1}")
    return SEED_BASE + candidate_index


def candidate_id(candidate_index: int) -> str:
    return f"metric-product-seed-{candidate_seed(candidate_index):012d}"


def sample_id(candidate_index: int) -> str:
    candidate_seed(candidate_index)
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def candidate_stratum(candidate_index: int) -> CandidateStratum:
    candidate_seed(candidate_index)
    variant_index = candidate_index % len(VARIANTS)
    scenario_index = (candidate_index // len(VARIANTS)) % len(SCENARIOS)
    camera_index = (candidate_index // (len(VARIANTS) * len(SCENARIOS))) % len(CAMERAS)
    product_index = candidate_index // (len(VARIANTS) * len(SCENARIOS) * len(CAMERAS))
    return CandidateStratum(
        product=PRODUCTS[product_index],
        camera=CAMERAS[camera_index],
        scenario=SCENARIOS[scenario_index],
        variant=VARIANTS[variant_index],
    )
