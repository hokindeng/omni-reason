"""Frozen Task 352 identity, prompt, and annotation thresholds."""

TASK_ID = "Task_352"
TASK_NAME = "support_relation_loss_falling_onset_annotation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.1"
PROMPT = (
    "Track the cyan-outlined target object through the complete video. "
    "Label it SUPPORTED while another object physically supports it, switch to "
    "SUPPORT LOST at the first persistent loss of that support, and switch to "
    "FALLING at the first frame of sustained downward motion."
)

HDF5_FPS = 30.0
SUPPORT_ABSENCE_FRAMES = 3
FALLING_PERSISTENCE_FRAMES = 5
MIN_WORLD_VERTICAL_VELOCITY = 0.02
MIN_WORLD_FRAME_DROP = 0.0005
MIN_WORLD_WINDOW_DROP = 0.005
MAX_SUPPORT_TO_FALLING_GAP = 10

TARGET_OUTLINE_BGR = (255, 255, 0)
SUPPORTED_BGR = (80, 220, 120)
SUPPORT_LOST_BGR = (0, 165, 255)
NOT_FALLING_BGR = (200, 200, 200)
FALLING_BGR = (70, 70, 255)
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sample_id(candidate_index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
