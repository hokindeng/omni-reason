"""Frozen Task_238 configuration."""

TASK_ID = "Task_238"
TASK_NAME = "doodle_stroke_order_reconstruction"
PIPELINE_NAME = "task238-quickdraw-stroke-reconstruction"
PIPELINE_VERSION = "0.5.0-start-cued-fine-step-v2v-interpolation"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_238_doodle_stroke_order_reconstruction_data-pipeline/"
)
MANIFEST_URI = RAW_PREFIX + "selected_1200.jsonl"
UPSTREAM_URL_TEMPLATE = (
    "https://storage.googleapis.com/quickdraw_dataset/full/raw/{category}.ndjson"
)

CATEGORIES = (
    "airplane",
    "bicycle",
    "cat",
    "chair",
    "clock",
    "dog",
    "face",
    "fish",
    "flower",
    "house",
    "tree",
    "umbrella",
)
PER_CATEGORY = 100
SCAN_LIMIT = 5000

CANVAS_SIZE = 512
PADDING = 40
LINE_THICKNESS = 6
FPS = 12
MIN_DRAW_FRAMES = 36
MAX_DRAW_FRAMES = 108
FINAL_HOLD_FRAMES = 12
START_CUE_DRAWING_RATIO = 0.125
START_CUE_MIN_FRAMES = 6
START_CUE_MAX_FRAMES = 12
INPUT_KEYFRAME_STRIDE_FRAMES = 6

PROMPT = (
    "Transform the start-point-guided, jump-step doodle progression into a smooth, "
    "frame-complete drawing animation. Begin at the indicated location and reconstruct "
    "the missing in-between motion while preserving the visible stroke order, every "
    "pen-up boundary, the relative drawing speed, and the final geometry."
)
