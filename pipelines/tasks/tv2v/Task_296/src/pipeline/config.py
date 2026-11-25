"""Task 296 identity, source, window, and sparse-frame constants."""

from __future__ import annotations

import hashlib
import re

TASK_ID = "Task_296"
TASK_NAME = "sparse_frame_dance_motion_restoration"
TASK_DIRECTORY_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "0.3.0"
DATASET_NAME = "AIST Dance DB via Task_171 Raw"
AWS_REGION = "us-east-2"
S3_BUCKET = "__OMNI_TV2V_BUCKET__"

SOURCE_TASK_DIRECTORY = "Task_171_human_skeleton_annotation_data-pipeline"
RAW_PREFIX = f"raw/taxonomy/{SOURCE_TASK_DIRECTORY}"
RAW_S3_URI = f"s3://{S3_BUCKET}/{RAW_PREFIX}"
VIDEO_PREFIX = f"{RAW_PREFIX}/aist-dance-db/v1.0.0/videos"
PAIRING_AUDIT_KEY = f"{RAW_PREFIX}/audit/2026-08-02/2026-08-02_full_pairing_audit.json"
PAIRING_AUDIT_BYTES = 28_496_960
PAIRING_AUDIT_SHA256 = "6a8ce7f781ed9be4dc2bdae26c60c8ef9c744a5d16fc6ddbbbc41fa51dd29059"
PAIRING_AUDIT_VERSION_ID = "_w_H_z.1EAE.oPD.Kae1PxcsRhHRWRlD"

PROMPT = (
    "Restore smooth continuous dance motion in the Input. The Input preserves every fourth "
    "original frame and the final frame, while positions between those visible anchors repeat "
    "the preceding anchor. Fill the missing motion between anchors without changing the dancer, "
    "appearance, camera, background, frame rate, frame count, resolution, or timeline."
)
PROMPT_FILE_SHA256 = hashlib.sha256((PROMPT + "\n").encode("utf-8")).hexdigest()

WIDTH = 1920
HEIGHT = 1080
FPS = 60
TARGET_FRAMES = 100
ANCHOR_STRIDE = 4
MAX_TARGET_SOURCE_RGB_MAE = 6.0
MAX_ANCHOR_RGB_MAE = 6.0
MAX_HOLD_RGB_MAE = 6.0

EXPECTED_PAIR_COUNT = 12_672
EXPECTED_ADMITTED_PAIR_COUNT = 12_669
EXPECTED_STRUCTURAL_WINDOW_COUNT = 99_937
EXPECTED_CANDIDATE_COUNT = 99_937
EXPECTED_CANDIDATES_BY_SPLIT = {"train": 63_289, "validation": 4_968, "test": 31_680}
EXPECTED_SOURCE_FRAMES = 10_105_200
EXPECTED_WINDOW_LENGTH_RANGE = (92, 111)
# Frozen after the full pairing-audit census. This digest binds source identity,
# balanced boundaries, and the stride-4 plus final-anchor policy.
EXPECTED_INVENTORY_SHA256 = "945079d4c707490f1dbfa2fb8cdeb0ee1799f02233ec9459dde4fcea8af22ffb"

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
