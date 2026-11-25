from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_335"
TASK_NAME = "tone_mapped_hdr_to_rich_color_short_exposure_rendering"
MODALITY = "v2v"
PIPELINE_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "1.3.0"
WORKFLOW_RELEASE = "engineering-workflow/3.5.1"
EVIDENCE_PROTOCOL = "engineering-workflow/3.5.0"

SOURCE_PROJECT = "S2R-HDR"
SOURCE_PROJECT_URL = "https://openimaginglab.github.io/S2R-HDR/"
SOURCE_CODE_REPOSITORY = "https://github.com/OpenImagingLab/S2R-HDR"
SOURCE_CODE_COMMIT = "902049999c0d7d4bc8dc092284923b1959aa531b"
SOURCE_LICENSE = "CC BY 4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"

FRAMES_PER_SCENE = 24
OUTPUT_FPS = 12.0
OUTPUT_WIDTH = 960
OUTPUT_HEIGHT = 540
OUTPUT_CODEC = "libx264"
OUTPUT_PIXEL_FORMAT = "yuv420p"
OUTPUT_CRF = 18
FFMPEG_VERSION = "8.1.2"
X264_COMMIT = "b35605ace3ddf7c1a5d67a2eb553f034aef41d55"
EXPECTED_FFMPEG_SHA256 = (
    "76fed56b0c8786344107a3d4bc2cf81c98c4f667f2750410cc56766c9404f511"
)
EXPECTED_FFPROBE_SHA256 = (
    "ab9719bf4abdc60c840ff6faeac505eda87a24ed9429c76ae0243faca66ebd5d"
)

SHORT_EXPOSURE = 1.0
GAMMA = 2.2
LOW_PERCENTILE = 1.0
HIGH_PERCENTILE = 99.0
TONE_MAP_COEFFICIENT = 5000.0

PROMPT_TEXT = (
    "Convert the bright, flat tone-mapped HDR video into a natural short-exposure "
    "rendering with richer color, stronger contrast, and controlled highlights. "
    "Preserve the scene geometry, motion, timing, scene identity, and camera trajectory."
)

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_335_tone_mapped_hdr_to_rich_color_short_exposure_rendering_data-pipeline"
)
VALIDATION_PREFIX_TEMPLATE = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_335_tone_mapped_hdr_to_rich_color_short_exposure_rendering/"
    "runs/{generation_run_id}/gate-b/"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_335_tone_mapped_hdr_to_rich_color_short_exposure_rendering/"
)


@dataclass(frozen=True)
class DatasetRepository:
    key: str
    url: str
    revision: str
    scene_start: int
    scene_end: int


DATASET_REPOSITORIES = (
    DatasetRepository(
        key="S2R-HDR",
        url="https://huggingface.co/datasets/iimmortall/S2R-HDR",
        revision="e135294d42ed5a41483bd51a0c7687bed171bdca",
        scene_start=0,
        scene_end=499,
    ),
    DatasetRepository(
        key="S2R-HDR-2",
        url="https://huggingface.co/datasets/iimmortall/S2R-HDR-2",
        revision="467f08faabe77ee18c6f0b2b78a66c2991bb0a6f",
        scene_start=500,
        scene_end=999,
    ),
)

PILOT_SAMPLES_PER_STRATUM = 3
PILOT_SAMPLE_COUNT = 12
STRATUM_ORDER = (
    "FM/no-shake",
    "FM/shake",
    "LM/no-shake",
    "LM/shake",
)


def canonical_sample_id(ordinal: int) -> str:
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal <= 0:
        raise ValueError("ordinal must be a positive integer")
    if ordinal >= 1_000_000_000:
        raise ValueError("ordinal exceeds the canonical nine-digit range")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def repository_for_scene_number(scene_number: int) -> DatasetRepository:
    for repository in DATASET_REPOSITORIES:
        if repository.scene_start <= scene_number <= repository.scene_end:
            return repository
    raise ValueError("scene number is outside the frozen S2R-HDR range")
