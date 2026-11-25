from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_347"
TASK_NAME = "temporal_road_structure_bev_reconstruction"
TASK_MODALITY = "v2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"
DATASET_NAME = "PandaSet"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_347_temporal_road_structure_bev_reconstruction_data-pipeline"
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

FPS = 10.0
SEQUENCE_FRAMES = 80
WINDOW_FRAMES = 40
WINDOW_STRIDE = 10
CAMERA_NAMES = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
)
HEADING_REFERENCE_CAMERA = "front_camera"
WINDOW_STARTS = tuple(range(0, SEQUENCE_FRAMES - WINDOW_FRAMES + 1, WINDOW_STRIDE))
EXPECTED_CANDIDATE_COUNT = (
    len(SEMSEG_SEQUENCE_IDS) * len(WINDOW_STARTS) * len(CAMERA_NAMES)
)
INPUT_WIDTH = 640
INPUT_HEIGHT = 360
BEV_WIDTH = 512
BEV_HEIGHT = 512
METRES_PER_PIXEL = 0.2
EGO_PIXEL_Y = 410
MAX_TIME_DELTA_SECONDS = 0.075
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

# RGB. Class priority is the dictionary insertion order, lowest first.
OBSERVED_BACKGROUND = (28, 28, 28)
CLASS_COLORS = {
    7: (74, 74, 74),  # Road
    11: (0, 170, 255),  # Sidewalk
    12: (0, 200, 120),  # Driveway
    10: (255, 255, 255),  # Other Road Marking
    8: (255, 220, 0),  # Lane Line Marking
    9: (255, 45, 45),  # Stop Line Marking
}
CLASS_NAMES = {
    7: "Road",
    8: "Lane Line Marking",
    9: "Stop Line Marking",
    10: "Other Road Marking",
    11: "Sidewalk",
    12: "Driveway",
}
STATIC_OBSERVED_CLASS_IDS = frozenset({5, 6, *range(7, 13), *range(34, 43)})

TARGET_PROVENANCE = {
    "pair_type": "offline-derived-not-native",
    "supervision": [
        "lidar-points",
        "official-lidar-semantic-labels",
        "camera-intrinsics-and-poses",
        "lidar-poses",
        "camera-and-lidar-timestamps",
    ],
    "representation": "sparse-observed-static-road-structure",
    "dense_ground_truth": False,
    "dynamic_occupancy_included": False,
}


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str
    formal: bool = False

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if not (self.raw_root / "pandaset").is_dir():
            raise ValueError("Raw root must contain pandaset/<sequence>/")
        if self.formal and not str(self.output_root).strip():
            raise ValueError("Formal output root is required")
