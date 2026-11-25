"""Fixed Task_552 task and media contract."""

from __future__ import annotations

from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = TASK_ROOT.parents[2]
PROJECT = REPOSITORY.parent

TASK_ID = "Task_552"
TASK_NAME = "street_scene_city_option_selection"
PIPELINE_VERSION = "0.2.0"
DATASET = "BitRobot/FrodoBots-Mini-4K"
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}

WIDTH = 960
HEIGHT = 640
CONTENT_HEIGHT = 540
PANEL_HEIGHT = HEIGHT - CONTENT_HEIGHT
FPS = 10.0
NUM_FRAMES = 80
WINDOW_SECONDS = 8.0
MAX_TIMESTAMP_ERROR_SECONDS = 0.055
MAX_GPS_ERROR_SECONDS = 2.0

PROMPT = (TASK_ROOT / "prompt.txt").read_text(encoding="utf-8").rstrip("\n")
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_552_street_scene_city_option_selection_data-pipeline/"
)
