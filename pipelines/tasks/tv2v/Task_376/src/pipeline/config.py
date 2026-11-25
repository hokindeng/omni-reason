"""Frozen Task 376 identity, source, renderer, and split configuration."""

from __future__ import annotations

TASK_ID = "Task_376"
TASK_NAME = "era5_500hpa_geopotential_to_2m_temperature_translation"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
DATASET_NAME = "WeatherBench 2 / ERA5 1.5 degree conservative regrid"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_376_era5_500hpa_geopotential_to_2m_temperature_translation_data-pipeline"
)
RAW_STORE_BASENAME = "weatherbench2_era5_1p5deg_1959-2023_01_10.zarr"
RAW_STORE_URI = (
    f"{RAW_PREFIX}/{RAW_STORE_BASENAME}"
)
COASTLINE_RELATIVE_PATH = "assets/ne_110m_coastline.geojson"

UPSTREAM_STORE = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
)
UPSTREAM_HTTP_ROOT = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
)
UPSTREAM_GENERATION = "1705565169199016"
UPSTREAM_ETAG = "0fd2ce29e33cceca92f88d2da2ac7393"
UPSTREAM_ZMETADATA_SHA256 = (
    "0edf7981e8d07885312c611e5f9d53f84545e2f586506c3e7fe31e64395ee67b"
)
UPSTREAM_LICENSE_URL = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/LICENSE"
)
UPSTREAM_LICENSE_SHA256 = (
    "ffe05f9653f14ffd23322bf1ebecfd6dd519ba59726280b34593fcf69ccab60e"
)
UPSTREAM_LICENSE = "Copernicus Licence to Use Copernicus Products v1.2"
ATTRIBUTION = "Contains modified Copernicus Climate Change Service information 2026."
DISCLAIMER = (
    "Neither the European Commission nor ECMWF is responsible for any use that may "
    "be made of the Copernicus information or data it contains."
)

COASTLINE_SOURCE_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "v5.1.2/geojson/ne_110m_coastline.geojson"
)
COASTLINE_SHA256 = (
    "851f581ff5ffb844deed8ae1a9ce22e3c4bb3d74fa342cadb5d8e39b41ae7c3c"
)
COASTLINE_LICENSE = "Natural Earth public domain, vector release v5.1.2"

PROMPT = (
    "Translate this 16-step ERA5 500 hPa geopotential-height field video into "
    "the synchronized 2 m air-temperature field video at the exact same UTC "
    "timestamps and grid. Preserve the time order, map projection, geographic "
    "extent, resolution, coastlines, and frozen visualization conventions. Do "
    "not forecast future timestamps, shift the window, invent weather events, "
    "or copy numeric target values into text."
)

TIME_STEPS = 16
STEP_HOURS = 6
PRESSURE_LEVEL_HPA = 500
G0_M_S2 = 9.80665
FPS = 2.0
WIDTH = 960
HEIGHT = 600
MAP_HEIGHT = 484
TOP_HEIGHT = 56
BOTTOM_HEIGHT = 60
PROJECTION = "Plate Carree, longitude -180 to 180, latitude -90 to 90"
INVALID_COLOR_BGR = (255, 0, 255)

# Task-wide physical scales. They never vary by sample or frame. The formal Raw
# census records clipping rates and must fail if these bounds prove misleading.
Z500_RANGE_METERS = (4200.0, 6100.0)
T2M_RANGE_CELSIUS = (-90.0, 55.0)

EXPECTED_TIME_COUNT = 93544
EXPECTED_LEVELS_HPA = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
EXPECTED_LONGITUDE_COUNT = 240
EXPECTED_LATITUDE_COUNT = 121
EXPECTED_CANONICAL_WINDOWS = 5752
EXPECTED_SPLIT_COUNTS = {"train": 5296, "val": 182, "test": 274}

# Formal Gate B order: history boundary, three exact scientific event windows,
# split boundaries, and the final eligible window.
GATE_B_ORDINALS = [0, 4072, 5295, 5296, 5438, 5478, 5580, 5751]
