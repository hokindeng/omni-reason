from pathlib import Path

TASK_ID = "Task_277"
TASK_NAME = "event_guided_rgb_video_continuation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

DSEC_SOURCE_ID = "dsec"
DSEC_DATASET = "DSEC"
DSEC_ADAPTER_VERSION = "task277-dsec-event-rgb/2"
DSEC_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_277_event_to_rgb_video_reconstruction_data-pipeline/"
)
M3ED_SOURCE_ID = "m3ed"
M3ED_DATASET = "M3ED"
M3ED_ADAPTER_VERSION = "task277-m3ed-ovc-prophesee-event-rgb/1"
M3ED_RAW_PREFIX = "s3://m3ed-dist/processed/"

SOURCE_MANIFEST_SHA256 = (
    "fa065f9f6b6d2a64387c1ee7fe7ae19ea3815e6164041753c5a038f0776b87f7"
)
DSEC_INVENTORY_SHA256 = (
    "cd574dd2be5179ea2197ce8506eaf961bc6d7444961cfb990007bf3f43e8098e"
)
DSEC_CENSUS_SHA256 = "bac771a6d941562cfcda7fc868399002d49b6469ac207285ccc87b247a1fff43"
DSEC_ADAPTER_CONTRACT_SHA256 = (
    "b71707838517e9ecad237a76ac6a5547e0ba6d04730c6f0b51bb6b6216af851c"
)
M3ED_INVENTORY_SHA256 = (
    "d7d35025a7d09ca2c1258c44fdcb008d0d94b488536ec93e74485eb875cedc98"
)
M3ED_CENSUS_SHA256 = "97edd7e5a629fc9944772af4cedf412dd34e5c3d5d2b80c35320b17686a515e8"
M3ED_ADAPTER_CONTRACT_SHA256 = (
    "249f2707e4f8e230c6b43247a5bfef5989a8d96f7eed6df91d113112821f154c"
)
COMBINED_CENSUS_SHA256 = (
    "d0f4d6a63a7631203b591803054fcd739941f35d63aba646fc326b977f67e9d7"
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
GATE_A_ROOT = REPOSITORY_ROOT / "audit" / "2026-08-24_task277-multisource-gate-a"
REFERENCE_FRAME_COUNT = 20
TARGET_FRAME_COUNT = 81
EVENT_WINDOW_US = 50_000
FPS = 20
WIDTH = 640
HEIGHT = 480
PROMPT = (
    "Using the preceding RGB reference clip to preserve appearance, color, and the "
    "target-camera viewpoint, generate the next 81 frames from the same RGB camera. "
    "Use the temporally synchronized adjacent-camera event visualization to guide "
    "motion and brightness changes during the target interval. Preserve continuity "
    "from the reference; do not assume that the Event and RGB views are pixel-aligned."
)
REFERENCE_PATH = "reference/preceding_rgb.mp4"
EXPECTED_DSEC_CENSUS = 622
EXPECTED_M3ED_CENSUS = 1051
EXPECTED_COMBINED_CENSUS = 1673
