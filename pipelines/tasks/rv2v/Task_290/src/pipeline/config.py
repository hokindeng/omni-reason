from pathlib import Path


TASK_ID = "Task_290"
TASK_NAME = "camera_conditioned_novel_view_video_rerendering"
MODALITY = "rv2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

REFERENCE_PATH = "reference/camera_pose.json"
REFERENCE_SCHEMA = "task290-camera-pose/1"
PROMPT_TEXT = (
    "Rerender the complete input video from the stationary target camera specified "
    "by the camera reference. Preserve the same scene, subjects, action, geometry, "
    "lighting, frame count, and timing."
)

SOURCE_REPO = "KlingTeam/SynCamVideo-Dataset"
SOURCE_REVISION = "74e4fcaf4f20981ed67c2c129a50f01fb600e5c4"
SOURCE_DATASET = f"{SOURCE_REPO}@{SOURCE_REVISION}"
SOURCE_CAMERA = "cam01"
TARGET_CAMERAS = tuple(f"cam{index:02d}" for index in range(2, 11))
ALL_CAMERAS = (SOURCE_CAMERA, *TARGET_CAMERAS)

WIDTH = 1280
HEIGHT = 1280
FPS = 15.0
FRAME_COUNT = 81
DURATION_SECONDS = FRAME_COUNT / FPS
VIDEO_CODEC = "avc1"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_290_camera_conditioned_novel_view_video_rerendering_data-pipeline"
)
RAW_ARCHIVE_URI = f"{RAW_PREFIX}/SynCamVideo-Dataset/SynCamVideo-Dataset.tar.gz"
RAW_ARCHIVE_KEY = RAW_ARCHIVE_URI.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
RAW_ARCHIVE_VERSION_ID = "_FxRG1A_diVm3BtWjTzil6jMz.0PxVHX"
RAW_ARCHIVE_BYTES = 44_890_366_347
RAW_ARCHIVE_SHA256 = "433abd822aada4db5a66405089b4edbd1e1633482e427765bdbe58ed51c46557"
RAW_ARCHIVE_CHECKSUM_SHA256 = "SBWaPc+PmsrbWHgHlxF2bgWZXThw08eCyD0Cqc8B/A4=-5352"

EXPECTED_SCENES = 3400
EXPECTED_CANDIDATES = EXPECTED_SCENES * len(TARGET_CAMERAS)
SAMPLE_ID_DIGITS = 9
ARCHIVE_ROOT = "SynCamVideo-Dataset/train/f24_aperture5"


def candidate_ordinal(scene_id: str, target_camera: str) -> int:
    if (
        not isinstance(scene_id, str)
        or not scene_id.startswith("scene")
        or not scene_id.removeprefix("scene").isdigit()
    ):
        raise ValueError("scene identity is outside the frozen source order")
    scene_number = int(scene_id.removeprefix("scene"))
    if (
        scene_id != f"scene{scene_number}"
        or not 1 <= scene_number <= EXPECTED_SCENES
    ):
        raise ValueError("scene identity is outside the frozen source order")
    if target_camera not in TARGET_CAMERAS:
        raise ValueError("target camera is outside the frozen candidate order")
    camera_offset = TARGET_CAMERAS.index(target_camera)
    return (scene_number - 1) * len(TARGET_CAMERAS) + camera_offset


def canonical_sample_id(ordinal: int) -> str:
    if (
        not isinstance(ordinal, int)
        or isinstance(ordinal, bool)
        or not 0 <= ordinal < EXPECTED_CANDIDATES
    ):
        raise ValueError("candidate ordinal is outside the frozen Full range")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:0{SAMPLE_ID_DIGITS}d}"


def sample_id_for(scene_id: str, target_camera: str) -> str:
    return canonical_sample_id(candidate_ordinal(scene_id, target_camera))


DEFAULT_WORKER_ROOT = Path("/opt/task290")
DEFAULT_ARCHIVE = (
    DEFAULT_WORKER_ROOT
    / "artifacts"
    / "SynCamVideo-Dataset"
    / "SynCamVideo-Dataset.tar.gz"
)
DEFAULT_INVENTORY = (
    DEFAULT_WORKER_ROOT
    / "task290-source-census"
    / "syncam-source-inventory.jsonl"
)
