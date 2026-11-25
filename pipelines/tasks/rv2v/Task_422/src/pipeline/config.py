TASK_ID = "Task_422"
TASK_NAME = "reference_guided_cross_wrist_garment_manipulation_view_translation"
PIPELINE_VERSION = "0.1.0"

DATASET = "lehome/dataset_challenge_merged"
DATASET_REVISION = "17e8dee8fac294ffd21d250501d3b31bf8679042"
DATASET_SUBSET = "four_types_merged"
SOURCE_LICENSE = "Apache-2.0"
NATIVE_FPS = 30
WIDTH = 640
HEIGHT = 480
EPISODES = 1000
SOURCE_FRAMES = 265_798

SOURCE_INVENTORY_SCHEMA = "task421-lehome-source-inventory/1"
INVENTORY_SCHEMA = "task422-lehome-source-inventory/1"
REFERENCE_PATH = "reference/reference_video.mp4"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_421_synchronized_top_to_wrist_garment_manipulation_view_translation_data-pipeline/"
    f"lehome/{DATASET_REVISION}/{DATASET_SUBSET}/"
)

GARMENT_STRATA = (
    (0, 250, "top_short"),
    (250, 500, "top_long"),
    (500, 750, "pant_short"),
    (750, 1000, "pant_long"),
)
DIRECTIONS = (
    ("left", "right", "left-to-right"),
    ("right", "left", "right-to-left"),
)


def prompt_for(input_view: str, target_view: str) -> str:
    allowed = {(left, right) for left, right, _ in DIRECTIONS}
    if (input_view, target_view) not in allowed:
        raise ValueError(f"unsupported cross-wrist direction: {input_view}-to-{target_view}")
    return (
        "Using the synchronized top-view Reference video of this complete dual-arm "
        f"garment-folding episode, translate the {input_view}-wrist RGB Input into "
        f"the corresponding {target_view}-wrist RGB camera view over the same complete "
        "timeline. Preserve garment state, robot motion, contacts, frame order, full "
        "duration, and native 30 FPS timing."
    )
