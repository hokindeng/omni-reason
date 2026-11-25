from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_131"
TASK_NAME = "robot_table_manipulation_prediction"
PIPELINE_VERSION = "0.4.0"
VALIDATION_PR_NUMBER = 204
SOURCE_DATASET = "lerobot/robotwin_unified"
SOURCE_SPLIT = "train"
SOURCE_REVISION = "1287871839fae2296bc27b88a5457c3e1eba8e1f"
SOURCE_FPS = 30
OUTPUT_FPS = 30
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 480
INPUT_SOURCE_FRAMES = 30
INPUT_OUTPUT_FRAMES = 30
MINIMUM_TARGET_OUTPUT_FRAMES = 30
MAXIMUM_TARGET_OUTPUT_FRAMES = 1080
MINIMUM_VISIBLE_CONTEXT_SOURCE_FRAMES = 10
LIFT_POT_VISIBLE_CONTEXT_SOURCE_FRAMES = 25
HANGING_MUG_POST_RELEASE_CONTEXT_SOURCE_FRAMES = 10
VISUAL_MOTION_PERSISTENCE_FRAMES = 3
VISUAL_MOTION_PIXEL_THRESHOLD = 18
VISUAL_MOTION_RATIO_THRESHOLD = 0.003
MOTION_THRESHOLD = 0.02
GRIPPER_CLOSE_THRESHOLD = 0.10
GRIPPER_RELEASE_THRESHOLD = 0.05
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_ROOT = (
    "raw/taxonomy/Task_131_robot_table_manipulation_prediction_data-pipeline/"
    f"lerobot/robotwin_unified/{SOURCE_REVISION}"
)
CAMERA_KEY = "observation.images.cam_high"
EPISODES_PER_ROBOTWIN_TASK = 550
ROBOTWIN_TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)


@dataclass(frozen=True)
class PipelineConfig:
    output_root: Path
    cache_root: Path
    region: str = "us-east-2"
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
