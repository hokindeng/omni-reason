from __future__ import annotations

TASK_ID = "Task_696"
TASK_NAME = "instruction_conditioned_procedural_execution_outcome_continuation"
PIPELINE_VERSION = "0.1.0"
DATASET = "CaptainCook4D"
SOURCE_REVISION = "annotations:a8a920a3293c4db27099a20ddbe3a3a9be1283e3"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_696_instruction_conditioned_procedural_execution_outcome_continuation_data-pipeline/"
)
HALF_WINDOW_FRAMES = 180
CODEC = "libx264"
CRF = 0
PRESET = "medium"
PIXEL_FORMAT = "yuv420p"

PROMPT_TEMPLATE = (
    'Continue the egocentric procedure while following this instruction: "{instruction}". '
    "Generate the immediately following real execution, keeping the same person, kitchen, "
    "objects, camera, and ongoing physical state consistent with the input."
)


def normalize_instruction(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("instruction must be a string")
    normalized = " ".join(value.strip().split())
    if not normalized:
        raise ValueError("instruction must be non-empty")
    return normalized


def build_prompt(instruction: str) -> str:
    prompt = PROMPT_TEMPLATE.format(instruction=normalize_instruction(instruction))
    if "\n" in prompt or "\r" in prompt:
        raise ValueError("prompt must be one line with no trailing newline")
    return prompt
