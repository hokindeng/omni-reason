"""Frozen Task 242 constants."""

from __future__ import annotations

TASK_ID = "Task_242"
TASK_NAME = "radar_precipitation_nowcasting"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}

PIPELINE_NAME = "task242-sevir-vil-nowcasting"
PIPELINE_VERSION = "0.1.1"
DATASET_NAME = "SEVIR VIL"
CATALOG_URI = "s3://sevir/CATALOG.csv"
CATALOG_SHA256 = "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"
CATALOG_BYTES = 33_838_047
S3_DATA_PREFIX = "s3://sevir/data"

WIDTH = 384
HEIGHT = 384
FPS = 2
FRAME_MINUTES = 5
FULL_EVENT_FRAMES = 49
INPUT_FRAMES = 13
TARGET_FRAMES = 12
ECHO_THRESHOLD = 16
TEST_BOUNDARY = "2019-06-01 00:00:00"
WINDOWS = (
    (0, 13, 13, 25),
    (12, 25, 25, 37),
    (24, 37, 37, 49),
)

PROMPT = (
    "The Input video shows 13 consecutive weather-radar maps of Vertically Integrated "
    "Liquid (VIL) over one fixed region, sampled every five minutes. VIL summarizes the "
    "radar-estimated amount of liquid water through the atmospheric column; the categorical "
    "colors represent increasing encoded VIL intensity. This is precipitation nowcasting: "
    "infer how the same storm cells move and evolve from the observed sequence, including "
    "changes in position, shape, growth, decay, splitting, and merging. Generate the next 12 "
    "VIL radar frames for the same grid and color scale, covering the following 60 minutes at "
    "five-minute intervals."
)
