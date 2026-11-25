"""Fixed task semantics and source identity."""

import re

TASK_ID = "Task_712"
TASK_NAME = "pvdd_dynamic_scene_video_denoising"
VERSION = "0.1.1"
RAW_PREFIX = "raw/taxonomy/Task_712_pvdd_dynamic_scene_video_denoising_data-pipeline/"
BUCKET = "__OMNI_TV2V_BUCKET__"
PROMPT = "Remove sensor noise from this video while preserving the scene, fine detail, colors, geometry, and motion. Keep every frame in its original order.\n"
WIDTH, HEIGHT, FPS, FRAMES = 1920, 1080, 30, 30


def sample_id(candidate):
    source = candidate["source_id"]
    start = candidate["segment_start"]
    if not isinstance(source, str) or not re.fullmatch(r"T[0-9]{3}", source):
        raise ValueError("Unexpected PVDD source identity")
    if type(start) is not int or not 0 <= start < 1_000_000:
        raise ValueError("PVDD segment start exceeds stable ID bounds")
    # The original source number and segment start form an injective nine-digit ID.
    return f"{TASK_ID}_{TASK_NAME}_{source[1:]}{start:06d}"
