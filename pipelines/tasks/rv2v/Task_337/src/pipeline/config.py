"""Frozen Task 337 RV2V configuration."""

TASK_ID = "Task_337"
TASK_NAME = "robot_demonstration_completion_quality_visualization"
PIPELINE_NAME = "task337-rh20t-reference-rubric-completion-quality"
PIPELINE_VERSION = "1.3.0"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_337_robot_demonstration_completion_quality_visualization_data-pipeline/"
)
SOURCE_DATASET = "RH20T"
SOURCE_REVISION = "ae13524566502155941720083c9d5921e4100966"
CAMERA_POLICY = "official-in-hand-first-serial-v1"
REFERENCE_PATH = "reference/rating_rubric.png"
REFERENCE_VERSION = "task337-completion-quality-rubric-v2-large-type"
REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1440
VALIDATION_PREFIX_TEMPLATE = (
    "s3://__OMNI_RV2V_BUCKET__/validation/Task_337_robot_demonstration_completion_quality_visualization/"
    "runs/{generation_run_id}/gate-b/"
)
FINAL_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_337_robot_demonstration_completion_quality_visualization/"
)

PROMPT_TEMPLATE = """Evaluate the ENTIRE robot demonstration for this task:
"{task_description}"

Use the supplied completion-quality rubric Reference as the authoritative decision guide, including
its final-state, whole-episode, material-defect, and tie-break rules. Preserve every original frame,
frame order, timing, camera view, robot motion, object, and background. Add only the fixed panel with
the chosen status and, for a completed task, one quality score and matching highlighted tick. Use
large, clear text."""


def status_for_rating(rating: int) -> tuple[str, int | None]:
    if type(rating) is not int:
        raise ValueError(f"invalid RH20T rating: {rating!r}")
    if rating == 0:
        return "ROBOT FAILURE", None
    if rating == 1:
        return "TASK FAILURE", None
    if 2 <= rating <= 9:
        return "COMPLETED", rating
    raise ValueError(f"invalid RH20T rating: {rating!r}")
