"""Frozen Task 419 constants."""

from __future__ import annotations

TASK_ID = "Task_419"
TASK_NAME = "mrms_radar_precipitation_nowcasting"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}

PIPELINE_NAME = "task419-noaa-mrms-reflectivity-nowcasting"
PIPELINE_VERSION = "1.0.1"
DATASET_NAME = "NOAA MRMS MergedReflectivityQCComposite_00.50"
SOURCE_BUCKET = "noaa-mrms-pds"
SOURCE_REGION = "us-east-1"
SOURCE_PREFIX = "CONUS/MergedReflectivityQCComposite_00.50/"

SOURCE_LOCK_SHA256 = "956a97d0001ee1a4c1b87f6b749e3a57a0bfe781f97f632e9b411ad464e1dda8"
CONFIRMATION_SHA256 = "293983b3ece82d18f3725ed5e0f9675dd2cf2f0e9ccb46d520be04d2bfec1aac"
RAW_MANIFEST_SHA256 = "60e7df85d2af6ee89321d690b4cd2652d8e5d08a4ee9a0e8fc21c252e077f5a3"
ALL_KEYS_SHA256 = "e0910e0a72bd67b0c7da398fb27fe43497d89f57c6f296c5b8cfa0be30536e2c"

WIDTH = 512
HEIGHT = 512
FPS = 8
INPUT_FRAMES = 24
TARGET_FRAMES = 24
TOTAL_FRAMES = 48

PROMPT = (
    "Forecast the next 48 minutes of radar-reflectivity evolution from the preceding "
    "48 minutes, preserving geographic alignment while evolving storm motion, growth, "
    "decay, shape, and intensity. Colors encode reflectivity intensity: near-black is "
    "below 5 dBZ; cyan, teal, and green are 5-25 dBZ; yellow-green and yellow are "
    "25-35 dBZ; orange and red are 35-55 dBZ; magenta and purple are 55-70 dBZ; "
    "white is at least 70 dBZ; and dark gray means missing or no coverage."
)

LEVELS_DBZ = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70)
COLORS_RGB = (
    (7, 12, 20),
    (0, 190, 255),
    (0, 230, 220),
    (0, 190, 70),
    (0, 235, 40),
    (170, 245, 0),
    (255, 235, 0),
    (255, 170, 0),
    (255, 80, 0),
    (235, 0, 0),
    (170, 0, 0),
    (245, 0, 210),
    (150, 0, 220),
    (80, 70, 255),
    (245, 245, 255),
)
MISSING_COLOR_RGB = (24, 24, 28)
