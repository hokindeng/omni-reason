TASK_ID = "Task_421"
TASK_NAME = "synchronized_top_to_wrist_garment_manipulation_view_translation"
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

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_421_synchronized_top_to_wrist_garment_manipulation_view_translation_data-pipeline/"
    f"lehome/{DATASET_REVISION}/{DATASET_SUBSET}/"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_421_synchronized_top_to_wrist_garment_manipulation_view_translation/"
)

GARMENT_STRATA = (
    (0, 250, "top_short"),
    (250, 500, "top_long"),
    (500, 750, "pant_short"),
    (750, 1000, "pant_long"),
)
WRIST_VIEWS = ("left", "right")


def prompt_for(view: str) -> str:
    if view not in WRIST_VIEWS:
        raise ValueError(f"unsupported wrist view: {view}")
    return (
        f"Translate this top-view video of a dual-arm robot folding a garment into the "
        f"synchronized {view}-wrist RGB camera view from the same episode and timeline. "
        "Preserve the garment state, robot motion, frame order, complete duration, and "
        "native 30 FPS timing."
    )
