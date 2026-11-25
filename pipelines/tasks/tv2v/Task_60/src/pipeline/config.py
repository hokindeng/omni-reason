"""Stable Task_60 TCOW constants; no credential or machine-local values."""

from __future__ import annotations

TASK_ID = "Task_60"
TASK_NAME = "tcow_occlusion_state_completion"
DATASET_DIRECTORY = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "tcow_rubric_occlusion_state_completion"
PIPELINE_VERSION = "0.6.2"

SOURCE_DATASET = "TCOW Rubric"
RAW_URI_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_60_occlusion_state_completion"
SOURCE_SPLIT = "rubric"

# Annotation-keyframe constraints for a candidate continuation pair.
MIN_INPUT_FRAMES = 10
MIN_TARGET_FRAMES = 10
OCCLUSION_BUFFER_FRAMES = 5
