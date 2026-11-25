"""Frozen task constants for Task 342."""

from __future__ import annotations

TASK_ID = "Task_342"
TASK_NAME = "atmospheric_turbulence_restoration"
PIPELINE_NAME = "tmt_official_dynamic_pairs"
PIPELINE_VERSION = "1.3.0"
DATASET_NAME = "TMT dynamic synthetic turbulence videos"
OFFICIAL_ARCHIVE_NAME = "turb_syn_videos.zip"
OFFICIAL_DRIVE_FILE_ID = "1LqqYHxfjhnlXdHjvtGlq201skJg34Owq"
PUBLISHER_REPORTED_ARCHIVE_BYTES = 23_198_950_041
EXPECTED_PAIR_COUNT = 4_684
EXPECTED_SPLIT_COUNTS = {"train": 3_500, "test": 1_184}
TARGET_CLIP_FRAMES = 81
MAX_CLIP_FRAMES = 90
SAMPLE_ID_SEGMENT_STRIDE = 1_000
FROZEN_ALIGNMENT_EXCLUSIONS = {
    1098: "train/{role}/diving_2316.mp4",
    1107: "train/{role}/diving_2325.mp4",
    1129: "train/{role}/diving_2349.mp4",
    1142: "train/{role}/diving_2364.mp4",
    1171: "train/{role}/diving_2402.mp4",
    2229: "train/{role}/rowing_0822.mp4",
    2806: "train/{role}/swimming_3084.mp4",
    2807: "train/{role}/swimming_3085.mp4",
    2910: "train/{role}/swimming_3224.mp4",
    3102: "train/{role}/volleyball_3975.mp4",
    3112: "train/{role}/volleyball_3988.mp4",
    3165: "train/{role}/volleyball_4062.mp4",
    3192: "train/{role}/volleyball_4094.mp4",
    3213: "train/{role}/volleyball_4122.mp4",
    3217: "train/{role}/volleyball_4126.mp4",
    3228: "train/{role}/volleyball_4142.mp4",
    3381: "train/{role}/wrestling_3790.mp4",
    3446: "train/{role}/wrestling_3872.mp4",
    4307: "test/{role}/rowing_0788.mp4",
    4579: "test/{role}/volleyball_4033.mp4",
    4618: "test/{role}/volleyball_4182.mp4",
}
RAW_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_342_atmospheric_turbulence_restoration_data-pipeline/"
    "turb_syn_videos.zip"
)
PROMPT = (
    "Remove atmospheric turbulence distortion from this video and restore a "
    "turbulence-free video. Correct spatially varying blur and local nonlinear "
    "geometric warping while preserving the original scene content, camera motion, "
    "subject motion, frame order, timing, framing, resolution, colors, textures, and "
    "illumination; do not crop, globally stabilize, recolor, retime, add, or remove anything."
)
