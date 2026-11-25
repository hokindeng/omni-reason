"""Frozen Task_171 identity, source, prompt, media, and render constants."""

from __future__ import annotations

import re

TASK_ID = "Task_171"
TASK_NAME = "human_skeleton_annotation"
TASK_DIRECTORY_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "1.0.0"
DATASET_NAME = "AIST++ / AIST Dance Video Database"
AWS_REGION = "us-east-2"
S3_BUCKET = "__OMNI_TV2V_BUCKET__"

RAW_PREFIX = f"raw/taxonomy/{TASK_DIRECTORY_NAME}"
RAW_S3_URI = f"s3://{S3_BUCKET}/{RAW_PREFIX}"
VIDEO_PREFIX = f"{RAW_PREFIX}/aist-dance-db/v1.0.0/videos"
KEYPOINTS_KEY = f"{RAW_PREFIX}/aistplusplus/v1.0/annotations/keypoints2d.zip"
KEYPOINTS_BYTES = 1_316_187_461
KEYPOINTS_SHA256 = "e108a10718b805f8a909bdb590778934483e7208251ec2aae58693803b0a98d8"
KEYPOINTS_VERSION_ID = "nuxKaJQDHsS_IPIJPSeHWpX7SW4au_X4"
PAIRING_AUDIT_KEY = (
    f"{RAW_PREFIX}/audit/2026-08-02/2026-08-02_full_pairing_audit.json"
)
PAIRING_AUDIT_BYTES = 28_496_960
PAIRING_AUDIT_SHA256 = "6a8ce7f781ed9be4dc2bdae26c60c8ef9c744a5d16fc6ddbbbc41fa51dd29059"
PAIRING_AUDIT_VERSION_ID = "_w_H_z.1EAE.oPD.Kae1PxcsRhHRWRlD"

PROMPT = (
    "Annotate the 2D human body skeleton throughout the video. In every frame, draw the "
    "available COCO keypoints as dots and connect them with bones, using blue for the "
    "left-side limbs, green for the right-side limbs, and yellow for the torso and head. "
    "Do not draw a keypoint when its 2D annotation is missing, invalid, low-confidence, or "
    "outside the frame, and do not draw any bone connected to an omitted keypoint. Keep "
    "everything else in the video unchanged."
)
PROMPT_FILE_SHA256 = "d1ae8387c3cb8c772d7b9439084571835f52bc6631f48384e828ee11832e251c"

WIDTH = 1920
HEIGHT = 1080
FPS = 60
WINDOW_FRAMES = 120
CONFIDENCE_THRESHOLD = 0.5
DOT_RADIUS = 8
BONE_WIDTH = 6
EXPECTED_PAIR_COUNT = 12_672
EXPECTED_ADMITTED_PAIR_COUNT = 12_669
EXPECTED_CANDIDATE_COUNT = 77_495

VALIDATION_ROOT = f"s3://{S3_BUCKET}/validation/{TASK_ID}_{TASK_NAME}"
FINAL_S3_URI = f"s3://{S3_BUCKET}/final/taxonomy/{TASK_ID}_{TASK_NAME}"


def sample_id(index: int) -> str:
    if index < 0 or index >= EXPECTED_CANDIDATE_COUNT:
        raise ValueError(f"candidate index must be in [0, {EXPECTED_CANDIDATE_COUNT})")
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def validation_s3_uri(generation_run_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", generation_run_id):
        raise ValueError("generation run ID must be a 64-character lowercase SHA-256")
    return f"{VALIDATION_ROOT}/runs/{generation_run_id}/gate-b"
