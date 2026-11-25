from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_271"
TASK_NAME = "visual_prompt_mask_propagation"
TASK_MODALITY = "v2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"
INVENTORY_WORKERS = 8

SOURCE_DATASET = "FudanCVL/MOSEv2"
SOURCE_SPLIT = "train"
SOURCE_REVISION = "24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704"
SHARED_RAW_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_182_first_frame_guided_single_object_video_segmentation/mosev2"
)
SOURCE_SNAPSHOT_URI = f"{SHARED_RAW_ROOT}/source_snapshot/"

EXPECTED_TRAIN_VIDEOS = 3_666
EXPECTED_SOURCE_OBJECT_TRACKS = 7_631
EXPECTED_SOURCE_FRAMES = 311_843
EXPECTED_PRE_FILTER_CANDIDATES = 3_666
MINIMUM_SEQUENCE_FRAMES = 4
EXPECTED_TEMPORAL_LENGTH_EXCLUSIONS = 19
EXPECTED_TEMPORAL_ELIGIBLE_CANDIDATES = 3_647
VISUAL_SIGNAL_EXCLUSION_NUMERATOR = 85
VISUAL_SIGNAL_EXCLUSION_DENOMINATOR = 1_000
EXPECTED_VISUAL_SIGNAL_EXCLUSIONS = 310
EXPECTED_CANDIDATES = 3_337

PRESENTATION_FPS = 10.0
ENCODE_CRF = 18
ENCODE_KEYINT = 10
ENCODE_PROFILE = "high"
ENCODE_PIXEL_FORMAT = "yuv420p"
POINT_COLOR_RGB = (0xF5, 0xC5, 0x18)
POINT_OUTLINE_RGB = (255, 255, 255)
POINT_RADIUS = 8
POINT_OUTLINE_WIDTH = 1
OVERLAY_COLOR_RGB = (255, 0, 0)
OVERLAY_ALPHA_NUMERATOR = 1
OVERLAY_ALPHA_DENOMINATOR = 2
PROMPT = (
    "A yellow dot on the first frame marks one target object. Segment that object "
    "throughout the video: in every frame where it is visible, overlay a "
    "semi-transparent red mask that exactly covers it, including after it "
    "disappears and reappears. Do not cover any other object, leave frames where "
    "it is invisible unmarked, and keep everything else in the video unchanged."
)

META_TRAIN = {
    "uri": f"{SOURCE_SNAPSHOT_URI}meta_train.json",
    "filename": "meta_train.json",
    "bytes": 7_306_942,
    "sha256": "f8ac45f8563f22588ca0e275cbd04c307346db5a46d7a11fdd2b3ff1eaebbec2",
    "version_id": "ealJ0bHie9cdN722e9c8N8DXTZqmbDEM",
}

TRAIN_ARCHIVE_PARTS = (
    {
        "uri": f"{SOURCE_SNAPSHOT_URI}train.tar.gz.aa",
        "filename": "train.tar.gz.aa",
        "bytes": 21_474_836_480,
        "sha256": "d1bdbd3e7a665b63aaf90db87f1a4e1133430e1c23b5bf86e110e8807688bfe5",
        "version_id": "ABZrpPicO7XQrbA09gfgfW0jAeV5ToRp",
    },
    {
        "uri": f"{SOURCE_SNAPSHOT_URI}train.tar.gz.ab",
        "filename": "train.tar.gz.ab",
        "bytes": 21_474_836_480,
        "sha256": "a9baa1c92ec4be37efdf8a054e93fc8107e28223b8ff313d24a59b8c3fe4a87c",
        "version_id": "DGrCo86h6CnOHEFSGltmnFVl2h8dUVke",
    },
    {
        "uri": f"{SOURCE_SNAPSHOT_URI}train.tar.gz.ac",
        "filename": "train.tar.gz.ac",
        "bytes": 15_035_806_516,
        "sha256": "ef8abb89a35267a74c1a9f3c6b00079e2ee9e344cd9dad98d062e5a072c97899",
        "version_id": "22JNq3my3atSvh4yijp4tSakt3qqvqjG",
    },
)


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
