TASK_ID = "Task_420"
TASK_NAME = "rgb_to_event_camera_motion_translation"
PIPELINE_VERSION = "0.2.0"
WIDTH = 640
HEIGHT = 480
FPS = 20.0
NUM_FRAMES = 40
PROMPT = (
    "Translate the synchronized RGB video into the event-camera motion-pulse "
    "representation. Render positive brightness-change events in cyan and "
    "negative brightness-change events in red, preserve their timing and "
    "locations, and leave unchanged regions dark."
)
