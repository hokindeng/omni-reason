"""Frozen Task 384 source, detector, rendering, and Prompt contract."""

TASK_ID = "Task_384"
TASK_NAME = "robot_touch_contact_onset_visualization"
PIPELINE_VERSION = "0.6.0"
DATASET = "VisGel official full vision2touch release"
SOURCE_SPLIT = "official-seen-and-unseen"

FPS = 20.0
INPUT_WIDTH = 768
INPUT_HEIGHT = 512
PANEL_HEIGHT = 160
TARGET_WIDTH = INPUT_WIDTH
TARGET_HEIGHT = INPUT_HEIGHT + PANEL_HEIGHT

REFERENCE_VERSION = "task384-answer-free-ui-layout-v1"
REFERENCE_PATH = "reference/annotation_layout.png"
REFERENCE_WIDTH = 1536
REFERENCE_HEIGHT = 320

TOUCH_AUDIT_WIDTH = 180
TOUCH_AUDIT_HEIGHT = 144
REFERENCE_FRAMES = 20
ENTER_THRESHOLD = 0.010
PRECONTACT_BASELINE_PERCENTILE = 90.0
CONTACT_RESPONSE_PERCENTILE = 90.0
CONTACT_RESPONSE_WINDOW_FRAMES = 40
RELEASE_RESPONSE_FRACTION = 0.10
ONSET_CONFIRMATION_FRAMES = 10
RELEASE_CONFIRMATION_FRAMES = 5
ONSET_DISPLAY_FRAMES = 5

CODEC = "libx264"
PRESET = "medium"
CRF = 18
PIXEL_FORMAT = "yuv420p"

TASK222_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_222_vision_to_tactile_video_prediction_data-pipeline/"
)
TASK222_GATE_B_RUN_ID = (
    "2d6c48e24221ddd6aa297c26884f9f1ac89d8cba80940397b301ff3549e85534"
)

PROMPT = (
    "Use the supplied Reference only for the general annotation layout, colors, typography, "
    "and progress-bar style; its placeholder positions are not an answer for this video. "
    "Preserve the complete RGB interaction and infer the first stable robot-object contact "
    "interval from the Input. Show PRE-CONTACT, CONTACT ONSET, IN CONTACT, and POST-CONTACT "
    "on a timeline, and mark the exact first stable-contact frame and stable-release frame "
    "when present.\n"
)
