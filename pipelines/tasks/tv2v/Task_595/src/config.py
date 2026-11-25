"""Frozen identity and source configuration for Task 595."""

from __future__ import annotations


TASK_ID = "Task_595"
TASK_NAME = "manim_instruction_conditioned_animation_continuation"
TASK_PREFIX = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "task595_manim_instruction_conditioned_animation_continuation_generator"
PIPELINE_VERSION = "0.7.0"

SOURCE_DATASET = "Chimanwakis/manim_animation_dataset"
SOURCE_REVISION = "3b1c1b958af55300c77e0602cacab8a4a3eeb23e"
SOURCE_FILE = "primary_maths_manim_sharegpt_final_6023.jsonl"
SOURCE_BYTES = 14_378_185
SOURCE_SHA256 = "9af06d285a8f282db0572f0cd75a5fa1d5bb8711e125c02ca72e01ec8b68b012"
SOURCE_VERSION_ID = "FHi6Ar9v5A.Y2eJo_MboCMsVt5eRg8oH"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_595_manim_instruction_conditioned_animation_continuation_data-generator/"
)
SOURCE_URI = RAW_PREFIX + f"source/{SOURCE_REVISION}/{SOURCE_FILE}"

MANIM_WIDTH = 1920
MANIM_HEIGHT = 1080
MANIM_FPS = 30


def sample_id(row_index: int) -> str:
    if row_index < 0:
        raise ValueError("row_index must be non-negative")
    return f"{TASK_PREFIX}_{row_index:09d}"
