from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_654"
TASK_NAME = "gps_coordinate_conditioned_rotating_globe_marking"
TASK_MODALITY = "v2v"
PIPELINE_NAME = "task654-geonames-rotating-globe"
PIPELINE_VERSION = "1.0.0"
DATASET_NAME = "GeoNames cities15000 (2026-09-22 snapshot) + Natural Earth II"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_654_gps_coordinate_conditioned_rotating_globe_marking_data-pipeline/"
)
CITIES_RAW_URI = RAW_PREFIX + "sources/cities15000.zip"
TEXTURE_RAW_URI = RAW_PREFIX + "sources/NE2_50M_SR_W.zip"
CITIES_SOURCE_URL = "https://download.geonames.org/export/dump/cities15000.zip"
TEXTURE_SOURCE_URL = "https://naciscdn.org/naturalearth/50m/raster/NE2_50M_SR_W.zip"

CITIES_BYTES = 3_359_366
CITIES_SHA256 = "4337eb85ddef43a7d6164ba4d49379c1ef866ce5ceacda0fb1378abfc8cea2dd"
CITIES_MEMBER = "cities15000.txt"
CITIES_MEMBER_BYTES = 8_533_687
CITIES_MEMBER_CRC32 = "87be8d18"

TEXTURE_BYTES = 88_903_451
TEXTURE_SHA256 = "7e0e07089b699a3cccad98dd1b2446390d8e3f8c5006359d477a329cebcafaa9"
TEXTURE_MEMBER = "NE2_50M_SR_W/NE2_50M_SR_W.tif"
TEXTURE_MEMBER_BYTES = 175_041_488
TEXTURE_WIDTH = 10_800
TEXTURE_HEIGHT = 5_400

EXPECTED_RAW_ROWS = 34_146
EXPECTED_CANDIDATES = 34_142
COORDINATE_DECIMALS = 6
EQUAL_AREA_LATITUDE_BANDS = 12
LONGITUDE_BANDS = 12
SPATIAL_SPLIT_CELL_DEGREES = 5

WIDTH = 640
HEIGHT = 360
FPS = 10
NUM_FRAMES = 80
GLOBE_CENTER_X = 320
GLOBE_CENTER_Y = 137
GLOBE_RADIUS = 118
COORDINATE_PANEL_TOP = 268
FONT_SIZE = 26
RING_RADIUS = 14
RING_WIDTH = 5
RING_RGB = (255, 32, 32)
FONT_RELATIVE_PATH = "assets/RobotoMono-wght.ttf"
FONT_SHA256 = "66a80e79d17e4c7cabd162e2916578a4cc08fd19eef6e2a643305eae9c567b2b"

PROMPT = (
    "Read the latitude and longitude shown in the input video. Copy the input "
    "exactly and draw a red hollow circle at that coordinate on the rotating "
    "Earth whenever it is visible. Hide the marker when the coordinate rotates "
    "behind the globe. Do not add or change any text.\n"
)

EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class PipelineConfig:
    cities_archive: Path
    texture_archive: Path
    output_root: Path
    repository_root: Path
    formal: bool = False
    verify_sources: bool = False

    def validate(self) -> None:
        if self.formal and sys.version_info[:2] != (3, 11):
            raise ValueError(
                "Formal Task 654 generation requires the frozen Python 3.11 runtime"
            )
        for path, label in (
            (self.cities_archive, "GeoNames archive"),
            (self.texture_archive, "Natural Earth archive"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        if self.output_root.exists() and not self.output_root.is_dir():
            raise ValueError(f"Output root is not a directory: {self.output_root}")
        if not (self.repository_root / ".git").exists():
            raise ValueError(
                f"Repository root is not a Git checkout: {self.repository_root}"
            )
