TASK_ID = "Task_351"
TASK_NAME = "physion_object_relative_velocity_visualization"
PIPELINE_NAME = "Task_351_physion_object_relative_velocity_visualization_data-pipeline"
PIPELINE_VERSION = "0.4.0"
PROMPT = (
    "Object A is marked by a magenta outline and an 'OBJECT A' label; "
    "object B is marked by a cyan outline and an 'OBJECT B' label. "
    "Show the current relative motion direction and speed of object B with respect to object A."
)
FPS = 30
SUPPORTED_FRAME_SIZES = frozenset({(256, 256), (512, 512)})
ZERO_SPEED_MPS = 0.01
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sample_id(candidate_index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
