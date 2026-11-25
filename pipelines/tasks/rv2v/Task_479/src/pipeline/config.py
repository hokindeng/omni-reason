TASK_ID = "Task_479"
TASK_NAME = "reference_guided_progressive_makeup_transfer"
TASK_FULL_ID = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.3.0"

WIDTH = 512
HEIGHT = 512
FPS = 24
FRAME_COUNT = 81
SOURCE_HOLD_END = 6
EYES_END = 31
LIPS_END = 51
SEED = 42
GUIDANCE_SCALE = 3.5
INFERENCE_STEPS = 28

PROMPT = (
    "Apply the reference makeup progressively: first the eye makeup, then the "
    "lip makeup, then reveal the remaining makeup and complexion result "
    "from left to right. Preserve identity and pose."
)

ART_COMMIT = "5ea3a9105eea9a87349e5e1aafa5f42734d185f0"
ART_LORA_REVISION = "05e1b4c5dfe43eee693c92d88d56e60383f69552"
KONTEXT_REVISION = "24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d"
