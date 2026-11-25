from __future__ import annotations

import numpy as np

TASK_ID = "Task_477"
TASK_NAME = "goes_ir_to_lightning_flash_extent_density"
TASK_ROOT_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "0.5.1"
SOURCE_BUCKET = "noaa-goes16"
SOURCE_DATASET = (
    "NOAA GOES-16 ABI L1b Radiances and GLM L2 Lightning Detections: "
    "Events, Groups, and Flashes"
)
ABI_PRODUCT = "ABI-L1b-RadC"
GLM_PRODUCT = "GLM-L2-LCFA"
LOGICAL_WIDTH = 750
LOGICAL_HEIGHT = 450
DISPLAY_SCALE = 2
WIDTH = LOGICAL_WIDTH * DISPLAY_SCALE
HEIGHT = LOGICAL_HEIGHT * DISPLAY_SCALE
FPS = 1.0
FRAMES = 12
FRAME_PERIOD_SECONDS = 300
STRIDE_FRAMES = 2
GLM_FILES_PER_FRAME = 15
WINDOW_DURATION_SECONDS = FRAMES * FRAME_PERIOD_SECONDS
SLOTS_PER_DAY = 24 * 60 * 60 // FRAME_PERIOD_SECONDS
MAX_START_SLOT = SLOTS_PER_DAY - FRAMES
WINDOWS_PER_DAY = MAX_START_SLOT // STRIDE_FRAMES + 1
VALIDATION_SAMPLES = 8
EXPECTED_PRIMARY = 10_000
EXPECTED_RESERVE = 600
EXPECTED_ELIGIBLE_CAPACITY = 10_842
EXPECTED_POOL_RAW_OBJECTS = 359_424
EXPECTED_POOL_RAW_BYTES = 243_136_090_456
EXPECTED_CANDIDATE_POOL_SHA256 = (
    "53437ea7dc77ea972a04afa574a6681a7ffd594ff1f50da8561dfc8c358c5df1"
)
LEGACY_GATE_B_CENSUS_SHA256 = (
    "a76fc4aeb5c6b9ff339007c993093b6097c881c109638164d419d8dc65ae7d87"
)
EXPECTED_CENSUS_SHA256 = (
    "8cf8a73e9e002c51c57cb5ae6579dadf1011886372071fc7ffa8230c10aee54f"
)
PRIMARY_SPLIT_COUNTS = {"train": 8_000, "val": 1_000, "test": 1_000}
RESERVE_SPLIT_COUNTS = {"train": 200, "val": 200, "test": 200}
ELIGIBLE_SPLIT_COUNTS = {"train": 8_340, "val": 1_251, "test": 1_251}
PROMPT = (
    "Reconstruct the synchronized GOES-16 GLM Flash Extent Density (FED) video "
    "from the GOES-16 ABI Band 13 infrared cloud video on the same 2 km fixed-grid "
    "tile and timeline. Each target frame represents footprint-weighted observed "
    "flashes per grid cell accumulated during the corresponding five-minute input "
    "interval; this is a reconstruction of concurrent lightning activity, not a "
    "forecast. Use the fixed categorical FED scale with class boundaries 0, 0.25, "
    "0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, and >256 flashes per cell. Black "
    "represents valid zero lightning; dark blue through cyan represents low FED; "
    "green, yellow, orange, and red represent progressively higher FED; magenta "
    "and near-white represent the highest FED classes. Gray marks invalid ABI "
    "cells and is not a FED value. Preserve the exact spatial alignment, temporal "
    "order, valid zero-lightning regions, and invalid-cell mask throughout the "
    "video.\n"
)
ABI_MIN_K = 190.0
ABI_MAX_K = 310.0
INVALID_RGB = np.asarray([70, 70, 70], dtype=np.uint8)
TILES = (
    {"name": "tile-0-west-central", "row_start": 300, "col_start": 700},
    {"name": "tile-1-south-central", "row_start": 500, "col_start": 850},
    {"name": "tile-2-southeast", "row_start": 450, "col_start": 1300},
    {"name": "tile-3-northeast", "row_start": 200, "col_start": 1200},
)
FED_BIN_UPPER_BOUNDS = np.asarray(
    [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0],
    dtype=np.float64,
)
FED_PALETTE = np.asarray(
    [
        [0, 0, 0],
        [18, 38, 105],
        [12, 82, 170],
        [0, 132, 210],
        [0, 183, 205],
        [22, 205, 125],
        [112, 222, 38],
        [218, 224, 18],
        [255, 181, 5],
        [250, 112, 5],
        [230, 42, 24],
        [190, 0, 82],
        [250, 238, 250],
    ],
    dtype=np.uint8,
)
