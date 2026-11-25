"""Frozen Task 417 generation constants."""

from __future__ import annotations


TASK_ID = "Task_417"
TASK_NAME = "visible_wrist_gripper_opening_state_overlay"
PIPELINE_NAME = "task417-visible-wrist-gripper-amplitude-overlay"
PIPELINE_VERSION = "1.1.0"
SOURCE_DATASET = "OpenDriveLab/FreeTacMan"
SOURCE_REVISION = "030316fb41d6fa1e58cccb4bbe0f6fddbb932671"
SOURCE_CODE_REVISION = "9285740a5d33385d3a9cf5ccdb185e3387b547bd"

HUD_HEIGHT = 96
MIN_SOURCE_FRAMES = 1

# These are replaced only by a reviewed source-census change.  They intentionally
# remain global so the same physical jaw distance maps to the same amplitude in
# every task and split.
AMPLITUDE_DISTANCE_MIN = 15.0
AMPLITUDE_DISTANCE_MAX = 130.0
AMPLITUDE_COLOR = (37, 194, 111)

PROMPT = (
    "Reproduce the complete wrist-camera video without cropping, skipping, or "
    "reordering frames. Extend the canvas downward with a persistent status HUD. "
    "For every source frame, show only the calibrated normalized gripper amplitude "
    "as a percentage and horizontal bar. Preserve the source view and timing "
    "exactly. Do not add motion-state, tactile, force, contact, action-command, "
    "or task-success annotations."
)
