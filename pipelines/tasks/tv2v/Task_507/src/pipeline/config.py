"""Frozen Task_507 identities and media rules."""

from __future__ import annotations

import re

TASK_ID = "Task_507"
TASK_NAME = "monocular_video_to_3d_human_mesh_recovery"
TASK_DIRECTORY_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_NAME = "gvhmr_bedlam2_incam_mesh_only"
PIPELINE_VERSION = "0.3.0"
DATASET_NAME = "AIST++ / AIST Dance Video Database (Task_171 Raw reuse)"

AWS_REGION = "us-east-2"
S3_BUCKET = "__OMNI_TV2V_BUCKET__"
SOURCE_TASK_DIRECTORY = "Task_171_human_skeleton_annotation_data-pipeline"
SOURCE_RAW_PREFIX = f"raw/taxonomy/{SOURCE_TASK_DIRECTORY}"
VIDEO_PREFIX = f"{SOURCE_RAW_PREFIX}/aist-dance-db/v1.0.0/videos"
PAIRING_AUDIT_KEY = (
    f"{SOURCE_RAW_PREFIX}/audit/2026-08-02/2026-08-02_full_pairing_audit.json"
)
PAIRING_AUDIT_VERSION_ID = "_w_H_z.1EAE.oPD.Kae1PxcsRhHRWRlD"
PAIRING_AUDIT_BYTES = 28_496_960
PAIRING_AUDIT_SHA256 = (
    "6a8ce7f781ed9be4dc2bdae26c60c8ef9c744a5d16fc6ddbbbc41fa51dd29059"
)

SOURCE_FPS = 60
SOURCE_WINDOW_FRAMES = 120
OUTPUT_FPS = 30
OUTPUT_FRAMES = 60
WIDTH = 1920
HEIGHT = 1080
EXPECTED_PAIR_COUNT = 12_672
EXPECTED_ADMITTED_PAIR_COUNT = 12_669
EXPECTED_CANDIDATE_COUNT = 77_495
FULL_SAMPLE_COUNT = 10_000
FULL_EXISTING_PREFIX_COUNT = 11

GVHMR_REPOSITORY = "https://github.com/mkocabas/GVHMR_BEDLAM2.git"
GVHMR_COMMIT = "cac2d9dacc6b4b6f145ca02c2e6e616719fff916"
GVHMR_CHECKPOINT_NAME = "gvhmr_b2.ckpt"

PROMPT = (
    "Recover the principal person's temporally coherent 3D body mesh throughout the monocular "
    "video and render only the predicted shaded light-gray mesh on a black background in the "
    "original camera view. Preserve the source framing, timing, and camera projection, but do not "
    "retain the source person, scene, a binary mask, cut-out, skeleton, global-view animation, or "
    "audio."
)

VALIDATION_ROOT = f"s3://{S3_BUCKET}/validation/{TASK_ID}_{TASK_NAME}"
FINAL_S3_URI = f"s3://{S3_BUCKET}/final/taxonomy/{TASK_ID}_{TASK_NAME}"


def sample_id(index: int) -> str:
    if index < 0 or index >= EXPECTED_CANDIDATE_COUNT:
        raise ValueError(f"candidate index must be in [0, {EXPECTED_CANDIDATE_COUNT})")
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def validation_s3_uri(generation_run_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", generation_run_id):
        raise ValueError("generation run ID must be a lowercase SHA-256")
    return f"{VALIDATION_ROOT}/runs/{generation_run_id}/gate-b"
