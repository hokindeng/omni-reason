from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_322"
TASK_NAME = "reference_conditioned_physical_point_tracking"
MODALITY = "rv2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
SAMPLE_ID_DIGITS = 9
MAX_CANDIDATES = 10**SAMPLE_ID_DIGITS

UPSTREAM_REPOSITORY = "google-deepmind/tapnet"
UPSTREAM_COMMIT = "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9"
SOURCE_DATASET = f"{UPSTREAM_REPOSITORY}@{UPSTREAM_COMMIT}"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_322_reference_conditioned_physical_point_tracking_data-pipeline/"
    f"_upstream_mirror/{UPSTREAM_COMMIT}"
)

REFERENCE_PATH = "reference/query_frame.png"
QUERY_MODE = "first"
FPS = 25.0
PROMPT_TEXT = (
    "The Reference image shows the desired first frame of the Target video and is "
    "temporally aligned with frame 0 of the Input video. The center of the red "
    "marker identifies one specific material point on an object or scene surface. "
    "Track the projected location of that exact same surface point throughout the "
    "Input video. Do not keep the marker at a fixed screen coordinate, move it to "
    "the object center, or substitute a nearby point. Show no marker while the "
    "point is occluded or outside the frame, and resume tracking it when it becomes "
    "visible again. Do not draw a trajectory, and preserve the original video "
    "everywhere else."
)

MARKER_COLOR_RGB = (255, 45, 85)
MARKER_OUTLINE_RGB = (255, 255, 255)
MARKER_SCALE_DENOMINATOR = 64
MARKER_MIN_RADIUS = 4
MARKER_OUTLINE_WIDTH = 2
COORDINATE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    split: str
    archive_name: str
    archive_bytes: int
    archive_sha256: str
    archive_version_id: str
    container: str

    @property
    def archive_uri(self) -> str:
        return f"{RAW_PREFIX}/{self.archive_name}"


DAVIS = DatasetSpec(
    key="davis",
    split="validation",
    archive_name="tapvid_davis.zip",
    archive_bytes=1_668_710_491,
    archive_sha256="60eb6239c57a9877900c269d14637c2b6eece8fa280f59e4592324c6392031b6",
    archive_version_id="gacCplptXLc6scAfgk2I6TPaj4PTioFw",
    container="mapping",
)

RGB_STACKING = DatasetSpec(
    key="rgb_stacking",
    split="evaluation",
    archive_name="tapvid_rgb_stacking.zip",
    archive_bytes=187_291_581,
    archive_sha256="ba0cec640deb65ab510bc3920cdaf8b7a2e756fce9fb339199c557ade436b0cc",
    archive_version_id="AQzv0u0lR7DzOZpnPe8C0upY3z1cgA0L",
    container="sequence",
)

DATASET_ORDER = (DAVIS, RGB_STACKING)

SOURCE_CENSUS_SCHEMA = "task322-source-census/1"
SOURCE_CENSUS_CANDIDATE_COUNT = 2_145
SOURCE_CENSUS_SHA256 = (
    "78dc9a935d8737e26ff603ee9e86b6d7b7a9c2387ebbb12d6643c175a4ef43e2"
)
SOURCE_CENSUS_FILE_SHA256 = (
    "11b616252338e6995224a6998c28f030f611aaf8e72f28d656c1190e1cb05667"
)

GATE_B_SELECTION_SCHEMA = "rv2v-task322-validation-selection/1"
GATE_B_SAMPLE_COUNT = 8
GATE_B_SAMPLES_PER_DATASET = 4

DEFAULT_WORKER_ROOT = Path("/opt/task322")
DEFAULT_DAVIS_ARCHIVE = DEFAULT_WORKER_ROOT / "raw" / DAVIS.archive_name
DEFAULT_RGB_STACKING_ARCHIVE = (
    DEFAULT_WORKER_ROOT / "raw" / RGB_STACKING.archive_name
)


def canonical_sample_id(ordinal: int) -> str:
    if (
        not isinstance(ordinal, int)
        or isinstance(ordinal, bool)
        or ordinal < 0
        or ordinal >= MAX_CANDIDATES
    ):
        raise ValueError("candidate ordinal is outside the canonical nine-digit range")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:0{SAMPLE_ID_DIGITS}d}"


def marker_radius(width: int, height: int) -> int:
    if width <= 0 or height <= 0:
        raise ValueError("marker geometry must be positive")
    return max(MARKER_MIN_RADIUS, round(min(width, height) / MARKER_SCALE_DENOMINATOR))
