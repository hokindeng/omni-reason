import json
from pathlib import Path

TASK_ID = "Task_537"
TASK_NAME = "semantic_depth_to_rgb_video_synthesis"
PIPELINE_NAME = "Task_537_semantic_depth_to_rgb_video_synthesis_data-pipeline"
PIPELINE_VERSION = "0.2.0"
ENVIRONMENT = "ArchVizTinyHouseDay"
DIFFICULTY = "Data_hard"
CAMERA = "lcam_front"
FPS = 10.0
WIDTH = HEIGHT = 640
DEPTH_MIN_METERS = 0.0
DEPTH_MAX_METERS = 100.0
SEMANTIC_LEGEND = Path(__file__).resolve().parents[2] / "reference" / "semantic-label-legend.json"
SEMANTIC_COLORS = {
    row["id"]: tuple(row["rgb"])
    for row in json.loads(SEMANTIC_LEGEND.read_text())["labels"]
}

def archive(root: Path, modality: str) -> Path:
    return root / f"{modality}_{CAMERA}.zip"
