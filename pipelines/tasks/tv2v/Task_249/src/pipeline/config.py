"""Frozen Task 249 behavior and rendering constants."""

from __future__ import annotations

import hashlib


TASK_ID = "Task_249"
TASK_NAME = "next_active_object_anticipation"
MODALITY = "v2v"
PIPELINE_NAME = "task249-ego4d-sta-next-active-object"
PIPELINE_VERSION = "1.2.0"
SOURCE_DATASET = "Ego4D v2 FHO STA"

PROMPT_TEXT = (
    "Watch this four-second egocentric video and anticipate the next object the camera "
    "wearer will interact with. Output the same video. During the last second, overlay a "
    'two-line black banner with "NEXT: <object>" on line one and "ACTION: <action> | '
    'CONTACT: <seconds> s" on line two. On the final frame, draw a thin red bounding '
    "box around the anticipated object without covering it. Keep everything else unchanged."
)
PROMPT_SHA256 = hashlib.sha256(PROMPT_TEXT.encode("utf-8")).hexdigest()

ALLOWED_SPLITS = ("train", "val")
OBSERVATION_SECONDS = 4
OBSERVATION_FRAMES = 120
PRESENTATION_FPS = 30
OUTPUT_HEIGHT = 320
FRAME_CACHE_PNG_COMPRESSION = 3
BANNER_SECONDS = 1.0
BANNER_FRAMES = 30
BANNER_START_INDEX = OBSERVATION_FRAMES - BANNER_FRAMES
BANNER_HEIGHT_RATIO = 0.20
BANNER_MIN_HEIGHT = 60
BANNER_BGR = (0, 0, 0)
TEXT_BGR = (255, 255, 255)
BOX_BGR = (0, 0, 255)
BOX_THICKNESS = 2
BOX_PADDING = 4
BOX_MIN_INTERIOR = 10
TEXT_FONT = 2  # cv2.FONT_HERSHEY_DUPLEX
TEXT_THICKNESS = 1
TEXT_MIN_SCALE = 0.60
TEXT_MAX_SCALE = 0.72
TEXT_MARGIN = 8
TEXT_LINE_GAP = 5

# The released clips manifest maps this UID to an Ego4D Bristol object that returned
# AccessDenied for both HEAD and ranged GET under the accepted Ego4D profile on 2026-08-16.
# Freezing the exclusion keeps candidate IDs independent of local download state.
UNAVAILABLE_CLIP_UIDS = frozenset({"964575bd-afec-4815-af83-e93e60d46602"})

ENCODER_CODEC = "libx264"
ENCODER_PIXEL_FORMAT = "yuv444p"
ENCODER_PROFILE = "high444"
ENCODER_PRESET = "medium"
ENCODER_QUANTIZER = 0
VIDEO_TRACK_TIMESCALE = 90000

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_249_next_active_object_anticipation_data-pipeline/Ego4D/v2/"
)
VALIDATION_PREFIX_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_249_next_active_object_anticipation/runs/"
)
FINAL_PREFIX = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_249_next_active_object_anticipation/"


def display_category_name(name: str) -> str:
    """Return the official category's concise, human-readable primary label."""
    primary = name.split("_(", 1)[0]
    return " ".join(primary.replace("_", " ").split())


def display_ttc(time_to_contact: float) -> str:
    """Render an estimated TTC compactly while metadata retains the exact float."""
    return f"{time_to_contact:.2f}".rstrip("0").rstrip(".")


def banner_lines(
    noun: str,
    verb: str,
    time_to_contact: float,
) -> tuple[str, str]:
    return (
        f"NEXT: {display_category_name(noun)}",
        f"ACTION: {display_category_name(verb)} | CONTACT: {display_ttc(time_to_contact)} s",
    )


def banner_text(noun: str, verb: str, time_to_contact: float) -> str:
    return "\n".join(banner_lines(noun, verb, time_to_contact))


def generation_manifest_contract(config_sha256: str) -> dict[str, object]:
    return {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "observation_seconds": OBSERVATION_SECONDS,
        "observation_frames": OBSERVATION_FRAMES,
        "presentation_fps": PRESENTATION_FPS,
        "output_height": OUTPUT_HEIGHT,
        "banner_frames": BANNER_FRAMES,
        "banner_layout": "two-line-readable-primary-labels",
        "box_style": "complete-thin-padded-outline",
        "prompt_sha256": PROMPT_SHA256,
        "pipeline_config_sha256": config_sha256,
        "gt_scope": "official discrete STA annotation frame only",
    }
