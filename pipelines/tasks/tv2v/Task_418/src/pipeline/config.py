"""Frozen Task 418 task, source, rendering, and pilot-selection constants."""

from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_418"
TASK_NAME = "daytime_visible_to_clean_longwave_infrared_translation"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.1.1"
WORKFLOW_VERSION = "engineering-workflow/3.6.1"

PROMPT = (
    "Translate this daytime 0.64-micrometer visible weather sequence into the co-temporal "
    "10.3-micrometer clean longwave-infrared brightness-temperature video. Preserve the ABI "
    "fixed grid, scan timing, cloud geometry, motion, and temporal order."
)

DATASET = "NOAA GOES-16 ABI Reprocessed Level-1b Radiances"
SOURCE_BUCKET = "noaa-goes16"
SOURCE_PREFIX = "ABI-L1b-RadC-Reproc/"
SOURCE_REGION = "us-east-1"
SOURCE_WINDOW_START = "2019-04-02T00:00:00Z"
SOURCE_WINDOW_END = "2024-12-31T23:59:59Z"
SOURCE_GUIDE_VERSION = "GOES-R Series ABI Reprocessed L1b Product User Guide v1.1 (November 2024)"
SOURCE_DOC_COMMIT = "e0ab8e7dcb8174d3f7de0c1fd37a3704230f3ce4"
SOURCE_REGISTRY_COMMIT = "be73a322704eb8951cf592014f74e84b1d373f64"
SOURCE_TERMS = (
    "NOAA NODD open data; attribution requested; no implied NOAA endorsement; derived "
    "renderings must not be represented as original unaltered NOAA data"
)

INPUT_CHANNEL = "C02"
TARGET_CHANNEL = "C13"
FRAME_COUNT = 24
NOMINAL_CADENCE_SECONDS = 300
OUTPUT_FPS = 8
OUTPUT_SIZE = 512
C02_NATIVE_SCALE = 4
VISIBLE_CLIP_MAX = 1.2
VISIBLE_GAMMA = 2.2
BT_MIN_K = 190.0
BT_MAX_K = 320.0
MIN_GOOD_FRACTION = 0.99
# Keep the Sun at least nine degrees above the horizon while admitting the
# frozen winter and edge-tile Pilot windows verified by the full raw preflight.
MAX_SOLAR_ZENITH_DEGREES = 81.0
MAX_ROW_TIME_DELTA_SECONDS = 1.0
MIN_TARGET_MEAN_ABS_DELTA_K = 0.05
SOURCE_DOWNLOAD_WORKERS = 8

INVENTORY_SCHEMA = "task418-goes16-reprocessed-source-inventory/1"
RAW_SUBSET_SCHEMA = "task418-goes16-native-crop/1"
GENERATION_AUDIT_SCHEMA = "task418-generation-audit/1"
INVENTORY_RELATIVE_PATH = "source_manifests/2026-09-07_gate-b-source-inventory.json.gz"


@dataclass(frozen=True)
class Tile:
    tile_id: str
    center_latitude: float
    center_longitude: float
    c13_row_start: int
    c13_column_start: int
    utc_start_hour: int

    @property
    def c02_row_start(self) -> int:
        return self.c13_row_start * C02_NATIVE_SCALE

    @property
    def c02_column_start(self) -> int:
        return self.c13_column_start * C02_NATIVE_SCALE


TILES = {
    "northeast": Tile("northeast", 41.0, -74.0, 50, 1593, 16),
    "southeast": Tile("southeast", 31.0, -84.0, 451, 1139, 17),
    "great_lakes": Tile("great_lakes", 43.0, -88.0, 0, 1058, 17),
    "plains": Tile("plains", 38.0, -99.0, 184, 587, 18),
    "rockies": Tile("rockies", 40.0, -108.0, 127, 312, 18),
    "west_coast": Tile("west_coast", 37.0, -121.0, 274, 0, 19),
}

# Thirty distinct two-hour windows: five per tile and broad seasonal/year coverage.
PILOT_PLAN = (
    ("2019-05-20", "northeast"), ("2020-08-04", "northeast"),
    ("2021-10-27", "northeast"), ("2022-12-23", "northeast"),
    ("2024-06-20", "northeast"),
    ("2019-09-04", "southeast"), ("2020-04-13", "southeast"),
    ("2021-08-29", "southeast"), ("2022-01-16", "southeast"),
    ("2024-09-26", "southeast"),
    ("2019-11-11", "great_lakes"), ("2020-06-10", "great_lakes"),
    ("2021-02-15", "great_lakes"), ("2022-05-20", "great_lakes"),
    ("2024-01-12", "great_lakes"),
    ("2019-05-21", "plains"), ("2020-08-10", "plains"),
    ("2021-12-15", "plains"), ("2022-04-12", "plains"),
    ("2024-05-22", "plains"),
    ("2019-10-10", "rockies"), ("2020-09-08", "rockies"),
    ("2021-06-26", "rockies"), ("2022-12-22", "rockies"),
    ("2024-03-14", "rockies"),
    ("2019-07-15", "west_coast"), ("2020-01-16", "west_coast"),
    ("2021-10-24", "west_coast"), ("2023-08-20", "west_coast"),
    ("2024-11-20", "west_coast"),
)


def canonical_sample_id(ordinal: int) -> str:
    if ordinal < 0 or ordinal > 999_999_999:
        raise ValueError("ordinal must fit the canonical nine-digit range")
    return f"{TASK_SLUG}_{ordinal:09d}"


def season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def split_for_year(year: int) -> str:
    if year <= 2022:
        return "train"
    if year == 2023:
        return "validation"
    return "test"
