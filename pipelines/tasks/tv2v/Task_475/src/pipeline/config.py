"""Frozen Task_475 contract constants."""

from __future__ import annotations

from pathlib import Path

TASK_ID = "Task_475"
TASK_NAME = "front_rgb_to_automotive_radar_return_power"
PIPELINE_VERSION = "0.4.0"
DATASET_NAME = "Boreas Autonomous Driving Dataset"

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
SOURCE_MANIFEST_ROOT = TASK_ROOT / "source_manifests"
SOURCE_INVENTORY_PATH = SOURCE_MANIFEST_ROOT / "2026-09-11_boreas_9f_inventory.json.gz"
CENSUS_PATH = SOURCE_MANIFEST_ROOT / "2026-09-11_boreas_nine_frame_census.json"
CALIBRATION_HASHES_PATH = (
    SOURCE_MANIFEST_ROOT / "2026-09-08_boreas_calibration_hashes.json"
)
BUCKET = "boreas"
REGION = "us-west-2"
SOURCE_INVENTORY_DIGEST = (
    "5e2b186e4b5e5dfebc5e5eb4e61bc7fd01b56f130caefd55cf7765282df5fcef"
)
SELECTION_IDENTITY_DIGEST = (
    "59f09bd13ca95e70389948d3800e448a198d6beed4717f5f4ca2d3322a6b2ecd"
)

CLIP_LENGTH = 9
PAIR_THRESHOLD_US = 50_000
RADAR_PERIOD_US = 250_000
RADAR_PERIOD_TOLERANCE_US = 25_000
PRIMARY = {"train": 8_000, "val": 1_000, "test": 1_000}
RESERVE = {"train": 480, "val": 60, "test": 60}
SPLIT_BASE = {"train": 0, "val": 8_000, "test": 9_000}

FPS = 4
INPUT_VIDEO_CRF = 12
TARGET_VIDEO_CRF = 18
INPUT_WIDTH = 612
INPUT_HEIGHT = 512
TARGET_WIDTH = 640
TARGET_HEIGHT = 320
CART_RESOLUTION_M = 0.2384
RADAR_RANGE_OFFSET_M = -0.31
RADAR_MIN_RANGE_M = 2.5
RADAR_ENCODER_SIZE = 5600
RADAR_UPGRADE_TIME_S = 1_632_182_400
FRONT_FOV_CENSUS_CONTRACT_DIGEST = (
    "2d23625680a3afa9a44637bb33da69378020f403f681f717fbddcd71cfcc274d"
)
FRONT_FOV_RENDERER_CONTRACT_DIGEST = (
    "f6f73d765fb19566146f6527fa08261ecba0e2499d5a94f0903bae4290d51e91"
)

PROMPT = (
    "Given the nine front-facing RGB frames paired to consecutive Boreas Navtech "
    "radar scan midpoints, reconstruct the synchronized nine-frame automotive radar "
    "return-power video for only the forward region inside the front camera's "
    "calibrated horizontal field of view. Render the official radar power/FFT-intensity "
    "measurements in the frozen top-down camera-forward Cartesian grid, with the "
    "vehicle at bottom center, forward up, and right to the right; pixels outside the "
    "calibrated front-view wedge must be black. Preserve frame order and scene motion. "
    "Do not output calibrated physical reflectivity, depth, occupancy, LiDAR, future "
    "frames, annotations, timestamps, or legends.\n"
)

# Source-only Gate B selection. These primary-roster ordinals were frozen using
# official scene tags, split membership and camera-pose speed before Target QC.
GATE_B_SELECTION = (
    {
        "ordinal": 1_102,
        "tags": ("Sun", "Snow", "Loop"),
        "reason": "sunny winter train sequence; snow and medium-motion coverage",
    },
    {
        "ordinal": 1_905,
        "tags": ("Overcast", "Snow", "Snowing", "Loop"),
        "reason": "active-snowfall train sequence and lower-motion coverage",
    },
    {
        "ordinal": 8_324,
        "tags": ("Overcast", "Construction", "Loop"),
        "reason": "validation sequence with construction and high source-pose speed",
    },
    {
        "ordinal": 9_420,
        "tags": ("Sun", "Clouds", "Construction", "Loop"),
        "reason": "test sequence with sun/cloud transition and construction",
    },
    {
        "ordinal": 4_312,
        "tags": ("Overcast", "Rain", "Loop"),
        "reason": "rain train sequence and medium-motion coverage",
    },
    {
        "ordinal": 8_613,
        "tags": ("Sun", "Loop"),
        "reason": "sunny validation sequence and near-stationary coverage",
    },
    {
        "ordinal": 9_709,
        "tags": ("Clouds", "Rain", "Loop"),
        "reason": "rain test sequence and high-motion coverage",
    },
    {
        "ordinal": 2_520,
        "tags": ("Night", "Loop"),
        "reason": "night train sequence, low-light camera and high-motion coverage",
    },
)
