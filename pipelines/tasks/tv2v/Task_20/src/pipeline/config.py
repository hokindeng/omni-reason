"""Stable Task 20 task-level constants."""

from __future__ import annotations

TASK_ID = "Task_20"
TASK_NAME = "crowd_flow_direction"
DATASET_DIRECTORY = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "vscrowd_crowd_flow_direction"
PIPELINE_VERSION = "1.0.0"

SOURCE_DATASET = "VSCrowd"
RAW_URI_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_20_crowd_flow_direction/VSCrowd"
CANONICAL_SOURCE_SPLIT = "train"
HELD_OUT_SOURCE_SPLIT = "test"
EXPECTED_TRAIN_SEQUENCES = 497
EXPECTED_TEST_SEQUENCES = 137
EXPECTED_TOTAL_SEQUENCES = EXPECTED_TRAIN_SEQUENCES + EXPECTED_TEST_SEQUENCES

OUTPUT_FPS = 10.0
ARROW_SCALE = 3.0
ARROW_TIP_LENGTH = 0.3
DOT_RADIUS = 4
TRAIL_LENGTH = 5
GAUSSIAN_SIGMA = 30
HEATMAP_ALPHA = 0.30
OVERLAY_ALPHA = 0.40

PROMPT = (
    "Visualize the crowd flow by overlaying density, tracked head positions, short motion trails, "
    "and direction arrows on the video."
)
