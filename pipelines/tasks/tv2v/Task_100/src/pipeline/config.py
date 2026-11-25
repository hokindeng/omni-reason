"""Task 100 immutable task, source, sampling, and rendering contract."""

import json
from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_100"
TASK_NAME = "camera_ego_motion_trajectory_visualization"
PIPELINE_VERSION = "1.3.0"
TUM_DATASET_NAME = "TUM RGB-D Dataset and Benchmark"
DROID_DATASET_NAME = "DROID"


@dataclass(frozen=True)
class SourceSpec:
    sequence: str
    archive: str
    bucket: str
    key: str
    version_id: str
    sha256: str
    bytes: int

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


@dataclass(frozen=True)
class S3ObjectSpec:
    bucket: str
    key: str
    version_id: str
    sha256: str
    bytes: int
    etag: str
    checksum_crc64nvme: str

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


@dataclass(frozen=True)
class DroidSourceSpec:
    source_id: str
    lab: str
    manifest_index: int
    episode: str
    camera_serial: str
    video_frame_count: int
    video_width: int
    video_height: int
    h5: S3ObjectSpec
    video: S3ObjectSpec

    @property
    def sequence(self) -> str:
        return self.source_id

    @property
    def uri(self) -> str:
        return self.video.uri


# Repository policy permits one immutable Raw object to support multiple tasks.
# The cabinet archive is therefore referenced at its existing exact VersionId
# rather than copied into the Task 100 Raw namespace.
SOURCES = (
    SourceSpec(
        sequence="freiburg3_cabinet",
        archive="rgbd_dataset_freiburg3_cabinet.tgz",
        bucket="__OMNI_TV2V_BUCKET__",
        key=(
            "raw/taxonomy/"
            "Task_101_rgbd_depth_heatmap_visualization_data-pipeline/"
            "rgbd_dataset_freiburg3_cabinet.tgz"
        ),
        version_id="8VVxKH3LYa4h1OunFYRICBLAJkpy1xcI",
        sha256="2689527652c3443b373c2c016125210baba32192566cce76a1d5f04f7c0ba1d4",
        bytes=507_027_217,
    ),
    SourceSpec(
        sequence="freiburg3_structure_notexture_near",
        archive="rgbd_dataset_freiburg3_structure_notexture_near.tgz",
        bucket="__OMNI_TV2V_BUCKET__",
        key=(
            "raw/taxonomy/"
            "Task_100_camera_ego_motion_trajectory_visualization_data-pipeline/"
            "rgbd_dataset_freiburg3_structure_notexture_near.tgz"
        ),
        version_id="QA7zDFQUd6MAsQPZfLpBk7j0gKBo.p51",
        sha256="8de8aec62a63f4dab25a2e976e9de147293f14cfd6d19fc1a62464323d3725d1",
        bytes=432_202_427,
    ),
)
SOURCES_BY_SEQUENCE = {source.sequence: source for source in SOURCES}

DROID_LABS = (
    "AUTOLab",
    "CLVR",
    "GuptaLab",
    "ILIAD",
    "IPRL",
    "IRIS",
    "PennPAL",
    "RAD",
    "RAIL",
    "REAL",
    "RPL",
    "TRI",
)
DROID_SOURCES_PER_LAB = 10
DROID_ROSTER_PATH = Path(__file__).resolve().parents[2] / "config" / "droid_source_roster.v3.json"
DROID_RAW_PREFIX = (
    "raw/taxonomy/Task_12_object_motion_future_frame_prediction/"
    "DROID_720p_subset/"
)
DROID_MANIFEST_KEY = DROID_RAW_PREFIX + "_subset_manifest.json"


def _s3_object(value: dict) -> S3ObjectSpec:
    return S3ObjectSpec(
        bucket=value["bucket"],
        key=value["key"],
        version_id=value["version_id"],
        sha256=value["sha256"],
        bytes=value["bytes"],
        etag=value["etag"],
        checksum_crc64nvme=value["checksum_crc64nvme"],
    )


def load_droid_roster(path: Path = DROID_ROSTER_PATH) -> tuple[S3ObjectSpec, tuple[DroidSourceSpec, ...]]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != "tv2v-task100-droid-source-roster/3":
        raise ValueError("unexpected Task 100 DROID source roster schema")
    manifest = _s3_object(record["manifest_object"])
    sources = tuple(
        DroidSourceSpec(
            source_id=item["source_id"],
            lab=item["lab"],
            manifest_index=item["manifest_index"],
            episode=item["episode"],
            camera_serial=item["camera_serial"],
            video_frame_count=item["video_frame_count"],
            video_width=item["video_width"],
            video_height=item["video_height"],
            h5=_s3_object(item["h5"]),
            video=_s3_object(item["video"]),
        )
        for item in record["sources"]
    )
    expected = len(DROID_LABS) * DROID_SOURCES_PER_LAB
    if len(sources) != expected:
        raise ValueError(f"DROID roster must contain exactly {expected} sources")
    if len({source.source_id for source in sources}) != len(sources):
        raise ValueError("DROID roster source IDs must be unique")
    if len({source.episode for source in sources}) != len(sources):
        raise ValueError("DROID roster episodes must be unique")
    for lab in DROID_LABS:
        if sum(source.lab == lab for source in sources) != DROID_SOURCES_PER_LAB:
            raise ValueError(f"DROID roster must contain ten sources for {lab}")
    if tuple(sorted(sources, key=lambda source: source.manifest_index)) != sources:
        raise ValueError("DROID roster must use increasing manifest order")
    return manifest, sources

DEFAULT_RAW_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_100_camera_ego_motion_trajectory_visualization_data-pipeline/"
    "source-cache-v1.3.0"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/tmp/tv2v-output/Task_100_camera_ego_motion_trajectory_visualization"
)
FINAL_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_100_camera_ego_motion_trajectory_visualization"
)
VALIDATION_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_100_camera_ego_motion_trajectory_visualization/runs"
)

FPS = 10.0
WIDTH = 640
HEIGHT = 480
FRAMES_PER_WINDOW = 60
WINDOW_STRIDE_FRAMES = 60
PER_SOURCE_CAP = 8
GRID_STEP_S = 0.1
MAX_GRID_TO_RGB_DELTA_S = 0.05
MAX_RGB_TO_POSE_DELTA_S = 0.02
MIN_PLANAR_PATH_M = 0.15
MIN_PLANAR_SPAN_M = 0.04

# A fixed task-wide privacy crop removes the top band that can contain people
# or institutional text in the cabinet sequence. The remaining pixels are not
# resized; they are centred on a same-size dark letterbox canvas.
INPUT_CROP_TOP_PX = 112
INPUT_CONTENT_HEIGHT = HEIGHT - INPUT_CROP_TOP_PX
INPUT_LETTERBOX_TOP_PX = (HEIGHT - INPUT_CONTENT_HEIGHT) // 2
DROID_INPUT_WIDTH = 640
DROID_INPUT_HEIGHT = 360
DROID_INPUT_LETTERBOX_TOP_PX = (HEIGHT - DROID_INPUT_HEIGHT) // 2

CANVAS_RGB = (7, 12, 22)
PATH_RGB = (55, 220, 255)
MARKER_RGB = (255, 221, 64)
AXIS_RGB = (73, 91, 117)
START_RGB = (236, 242, 255)
TEXT_RGB = (190, 206, 227)
LABEL_FONT_SIZE_PX = 14
CANVAS_PADDING_PX = 52
TARGET_PIXELS_PER_METRE = 400.0
PATH_WIDTH_PX = 5
MARKER_RADIUS_PX = 7

PROMPT = (
    "Visualize the camera's measured motion projected onto the first-frame "
    "camera right-forward plane as a growing 2D trajectory on a standalone "
    "dark canvas. Use the same physical scale of 400 pixels per metre for "
    "every clip. Plot camera-right horizontally and camera-forward vertically, "
    "draw the accumulated path in cyan, and mark the current position in "
    "yellow."
)
