"""Frozen Task 297 configuration."""

TASK_ID = "Task_297"
TASK_NAME = "gaze_primed_hand_object_interaction_phase_visualization"
PIPELINE_VERSION = "0.7.0"
DATASET = "HD-EPIC"
SOURCE_SPLIT = "publisher-release"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_297_hd_epic_gaze_hand_interaction_data-pipeline/HD-EPIC/"
)
ANNOTATION_COMMIT = "aa1f833febdfa14253328d11d0585c9eb1fe0b72"

FPS = 30.0
TARGET_FRAMES = 81
MIN_FRAMES = 72
MAX_FRAMES = 96
MIN_CONTEXT_BEFORE = 12
MIN_CONTEXT_AFTER = 12

LEFT_BGR = (255, 215, 0)
RIGHT_BGR = (255, 0, 220)
ENDPOINT_BGR = (0, 220, 255)
LEFT_ALPHA = 0.38
RIGHT_ALPHA = 0.38
ENDPOINT_ALPHA = 0.42
CONTOUR_WIDTH = 3
ENDPOINT_BOX_WIDTH = 5

HEADER_HEIGHT = 88
HEADER_FONT_PX = 48
HEADER_MIN_FONT_PX = 44
TIMELINE_BAR_HEIGHT = 30
TIMELINE_TOP_MARGIN = 12
TEXT_STROKE_PX = 2

CODEC = "libx264"
CRF = 18
PRESET = "medium"
PIXEL_FORMAT = "yuv420p"

PROMPT_TEMPLATE = (
    "Visualize the gaze-primed interaction endpoint associated with "
    "{object_reference}. "
    "Highlight the left and right hands with semi-transparent cyan and magenta "
    "masks, respectively, and trace each mask with a solid outline in the same "
    "color. "
    "Display the associated object and current phase in large, clear text at "
    "the top. Directly below it, add a phase progression bar: gray represents "
    "context, amber represents gaze priming, and green represents "
    "{event_name}, with a white marker for the current frame. On the frame "
    "where gaze priming transitions into interaction, "
    "highlight the associated object with a semi-transparent yellow mask and "
    "a bold yellow bounding box. Show the object highlight only on that frame "
    "while preserving the original video timing and appearance elsewhere."
)

CANDIDATE_SCHEMA = "task297-candidate-inventory/1"
