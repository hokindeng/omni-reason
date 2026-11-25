from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_350"
TASK_NAME = "road_traffic_control_facility_mask_and_label_overlay"
TASK_MODALITY = "v2v"
PIPELINE_VERSION = "0.2.0"
DATASET_NAME = "PandaSet"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_350_road_traffic_control_facility_mask_and_label_overlay_data-pipeline"
)
SOURCE_ARCHIVE_KEY = "pandaset.zip"
SOURCE_ARCHIVE_BYTES = 44_520_528_731
SOURCE_ARCHIVE_SHA256 = (
    "6e2f978fe8e98a8708ca00acae86415096868eccc2effe9826db57514582433e"
)
SEMSEG_SEQUENCE_IDS = (
    "001",
    "002",
    "003",
    "005",
    "011",
    "013",
    "015",
    "016",
    "017",
    "019",
    "021",
    "023",
    "024",
    "027",
    "028",
    "029",
    "030",
    "032",
    "033",
    "034",
    "035",
    "037",
    "038",
    "039",
    "040",
    "041",
    "042",
    "043",
    "044",
    "046",
    "052",
    "053",
    "054",
    "056",
    "057",
    "058",
    "064",
    "065",
    "066",
    "067",
    "069",
    "070",
    "071",
    "072",
    "073",
    "077",
    "078",
    "080",
    "084",
    "088",
    "089",
    "090",
    "094",
    "095",
    "097",
    "098",
    "101",
    "102",
    "103",
    "105",
    "106",
    "109",
    "110",
    "112",
    "113",
    "115",
    "116",
    "117",
    "119",
    "120",
    "122",
    "123",
    "124",
    "139",
    "149",
    "158",
)
CAMERAS = ("front_camera", "front_left_camera", "front_right_camera")
FPS = 10.0
WINDOW_FRAMES = 20
WINDOW_STRIDE = 10
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
MAX_TIME_DELTA_SECONDS = 0.075
MIN_VISIBLE_FRAMES = 10
MIN_MASK_PIXELS_PER_FRAME = 24
MASK_ALPHA = 112
CLASS_NAMES = {
    34: "Pylons",
    35: "Road Barriers",
    37: "Cones",
    38: "Construction Signs",
    39: "Temporary Construction Barriers",
}
CLASS_COLORS = {
    34: (255, 196, 0),
    35: (255, 72, 72),
    37: (255, 130, 190),
    38: (44, 190, 255),
    39: (204, 78, 255),
}
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str
    formal: bool = False

    def validate(self) -> None:
        if not (self.raw_root / "pandaset").is_dir():
            raise ValueError("raw root must contain pandaset/<sequence>/")
