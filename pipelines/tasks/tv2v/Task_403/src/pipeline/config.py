"""Frozen Task 403 identity, source, media, and rendering contract."""

from __future__ import annotations

import hashlib
import json


TASK_ID = "Task_403"
TASK_NAME = "dynamic_camera_intrinsics_depth_video_visualization"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.1"
DATASET = "princeton-vl/InFlux-Synth"
SOURCE_REPOSITORY = "https://github.com/princeton-vl/InFlux"
SOURCE_REPOSITORY_REVISION = "7f277144b2d4efd561f41741158913f436d83c43"
SOURCE_DATASET_REVISION = "5964b505c6d0f5539956d7131c57cb31e63326ec"
SOURCE_LICENSE = "CC-BY-4.0"
SOURCE_LICENSE_SHA256 = "2a4c215315bee4cb15a1d0bca04131aa6f1e78e98fd8713c09b16ff3907d323e"

BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = (
    f"raw/taxonomy/{TASK_SLUG}_data-pipeline/InFlux-Synth/"
    f"revisions/{SOURCE_DATASET_REVISION}/"
)
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"

PARTITION_RANGES = (
    ("indoors_full", "indoors", 515, 1039),
    ("nature_full", "nature", 508, 800),
)
EXPECTED_SCENES = 818
EXPECTED_INDOOR_SCENES = 525
EXPECTED_NATURE_SCENES = 293
EXPECTED_ARCHIVES = 2_454
EXPECTED_PUBLISHER_ARCHIVE_BYTES = 929_771_281_927
REQUIRED_ARCHIVES = ("Image.tar.gz", "Depth.tar.gz", "camview.tar.gz")
EXPECTED_SOURCE_FRAMES = 240
SAMPLE_FRAMES = 81
PRESENTATION_FPS = 24.0
WIDTH = 1280
HEIGHT = 720

DEPTH_UNIT = "meter_camera_space_z"
INVALID_PREDICATE = "not-finite-or-less-than-or-equal-to-zero"
INVALID_COLOR_RGB = (0, 0, 0)
PALETTE_SCALE = "fixed-task-wide-log-meters"
PALETTE_STOPS_M = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
PALETTE_COLORS_RGB = (
    (255, 0, 0),
    (255, 96, 0),
    (255, 255, 0),
    (128, 255, 0),
    (0, 220, 0),
    (0, 255, 255),
    (0, 160, 255),
    (0, 64, 255),
    (48, 0, 192),
    (0, 0, 96),
)
TARGET_LAYOUT = "full-frame-depth-only"
TARGET_OVERLAYS = "none"

INPUT_CRF = 10
TARGET_CRF = 10
VIDEO_PRESET = "medium"
VIDEO_THREADS = 1
VIDEO_CODEC = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
PROMPT = (
    "Render the same camera sequence as official metric depth using the "
    "fixed physical color scale while preserving exact frame alignment."
)


def render_contract() -> dict[str, object]:
    return {
        "depth_unit": DEPTH_UNIT,
        "invalid_predicate": INVALID_PREDICATE,
        "invalid_color_rgb": INVALID_COLOR_RGB,
        "palette_scale": PALETTE_SCALE,
        "palette_stops_m": PALETTE_STOPS_M,
        "palette_colors_rgb": PALETTE_COLORS_RGB,
        "width": WIDTH,
        "height": HEIGHT,
        "fps": PRESENTATION_FPS,
        "frames": SAMPLE_FRAMES,
        "target_layout": TARGET_LAYOUT,
        "target_overlays": TARGET_OVERLAYS,
        "window_selection": (
            "maximize-rounded-log-lfl-range-then-rounded-pose-path-then-earliest"
        ),
        "source_depth_modality": "Depth",
    }


def render_contract_sha256() -> str:
    payload = json.dumps(
        render_contract(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_contract() -> None:
    if sum(end - start + 1 for _, _, start, end in PARTITION_RANGES) != EXPECTED_SCENES:
        raise ValueError("Task 403 source scene range differs")
    if len(PALETTE_STOPS_M) != len(PALETTE_COLORS_RGB):
        raise ValueError("Task 403 palette stop/color counts differ")
    if any(a >= b for a, b in zip(PALETTE_STOPS_M, PALETTE_STOPS_M[1:])):
        raise ValueError("Task 403 palette stops must be strictly increasing")
    if INVALID_COLOR_RGB != (0, 0, 0):
        raise ValueError("Task 403 invalid depth must remain exact black")
    if (SAMPLE_FRAMES, WIDTH, HEIGHT, PRESENTATION_FPS) != (81, 1280, 720, 24.0):
        raise ValueError("Task 403 media contract differs")
    if PROMPT.endswith("\n") or "\r" in PROMPT:
        raise ValueError("Task 403 Prompt bytes must not contain a line ending")


validate_contract()
