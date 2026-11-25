"""Frozen view-transfer contract; no force/state overlay is a model input."""
import json
from pathlib import Path
TASK_ID = "Task_413"
TASK_NAME = "external_to_eye_in_hand_video_translation"
DATASET = "Arthur12137/SoftVTBench"
SOURCE_REVISION = "fd2793a19310b5ba4ac6518f9a17ff43d56f6651"
SUBSETS = ("object-rigid", "object-soft", "spatial-rigid", "spatial-soft")
FRAME_COUNT = 81
FPS = 20.0
REFERENCE_PATH = "reference/output_example_first_frame.png"
TASK_ROOT = Path(__file__).resolve().parents[2]
PROMPT = (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8").rstrip("\n")
CONTRACT = json.loads((TASK_ROOT / "design/contract-v1.json").read_text())
