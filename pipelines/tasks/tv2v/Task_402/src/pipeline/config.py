"""Frozen Task 402 identities and browser-safe Input media contract."""

from __future__ import annotations

TASK_ID = "Task_402"
TASK_NAME = "compositional_multi_instruction_video_editing"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
DATASET = "FireCRT/CoinVE-200K"
SOURCE_REVISION = "7989adca1088928414242c57dd62ce485f740889"
SOURCE_LICENSE = "CC BY-NC-SA 4.0"

BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_402_compositional_multi_instruction_video_editing_data-pipeline/"
)
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"

EXPECTED_METADATA_ROWS = 200_916
EXPECTED_METADATA_BYTES = 181_369_238
EXPECTED_METADATA_SHA256 = (
    "d1f0b643d2c5cc1cfe855351d2642fb1b6c0cb403f5301002111ac8c2246a5a6"
)
EXPECTED_GATE_B_SAMPLES = 8
MIN_NATIVE_FRAMES = 81
VALIDATION_MIN_SAMPLES = 6
VALIDATION_MAX_SAMPLES = 8
EXPECTED_ARCHIVE_CATALOG_SHA256 = (
    "57ad999575787cda749230b03626466cc87ba02909f1b1de19eb56636a196e6b"
)
EXPECTED_VIDEO_ARCHIVES = 115
EXPECTED_VIDEO_ARCHIVE_BYTES = 2_433_739_735_040
FULL_RAW_SLICE = "full/eligible-v1"

INPUT_TRANSCODE_POLICY = "ffmpeg-7.0.2-libx264-crf18-yuv420p-faststart-v1"
INPUT_OUTPUT_CODEC = "h264"
INPUT_OUTPUT_PIXEL_FORMAT = "yuv420p"
INPUT_TRANSCODE_ARGS = (
    "-map",
    "0:v:0",
    "-an",
    "-sn",
    "-dn",
    "-fps_mode",
    "passthrough",
    "-c:v",
    "libx264",
    "-preset",
    "medium",
    "-crf",
    "18",
    "-pix_fmt",
    INPUT_OUTPUT_PIXEL_FORMAT,
    "-threads",
    "1",
    "-movflags",
    "+faststart",
    "-map_metadata",
    "-1",
)

EXPECTED_ARCHIVES = {
    "input": {
        "path": "src_videos/src_video_069.tar",
        "bytes": 8_209_838_080,
        "lfs_sha256": "6351b8e790076d623b31410c8e594ea3f68138482baea60c275a9b17001048ee",
        "xet_hash": "b618ea2324e9c52f8f112cad0f9f6077b3ffba997fc4ddcb34c541bae8d6a668",
    },
    "target": {
        "path": "tgt_videos/tgt_video_040.tar",
        "bytes": 14_115_041_280,
        "lfs_sha256": "ab41b8bbaea07274e8fcfe28769ba2e8f05dc1bc163e5fad28323798264781cf",
        "xet_hash": "9064b73f1eab256bb25782e450866bf3bcea239c7dda588d36bff448ed6f709e",
    },
}
