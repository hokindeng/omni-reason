"""Frozen Task 627 constants."""

from pathlib import Path

TASK_ID = "Task_627"
TASK_NAME = "eye_in_hand_rgb_to_bilateral_tactile_video_translation"
TASK_KEY = f"{TASK_ID}_{TASK_NAME}"
DATASET = "Arthur12137/SoftVTBench"
SOURCE_REVISION = "fd2793a19310b5ba4ac6518f9a17ff43d56f6651"
SUBSETS = ("object-rigid", "object-soft", "spatial-rigid", "spatial-soft")
EXPECTED_EPISODES = 4000
FPS = 20.0
FRAME_COUNT = 81
STRIDE = 81
PIPELINE_VERSION = "0.1.1"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_627_eye_in_hand_rgb_to_bilateral_tactile_video_translation_data-pipeline/"
)

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
PROMPT = (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8").rstrip("\n")
