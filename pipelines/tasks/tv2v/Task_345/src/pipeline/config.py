"""Frozen Task 345 behavior, source identity, and media policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RawObject:
    relative_name: str
    key: str
    version_id: str
    size_bytes: int
    sha256: str


RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
)
LEGACY_MIRROR_REVISION = "aaaa81b07a7417e3b1ad7ad0eb588ee7960d4c92"
SOURCE_QUALITY_REVISION = "2dafb988f8854a0a801c40a697032e77de67b249"
SOURCE_QUALITY_METADATA_SHA256 = (
    "b3849e17b6b821044c87789c2b1108009a4c50a0b08d255cd908a97255916042"
)
PROMPT_PREFIX = "Extract the continuous video segment described by this event: "

ANNOTATION_OBJECTS = (
    RawObject(
        "train.json",
        (
            "raw/taxonomy/"
            "Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
            "upstream/annotations/extracted/train.json"
        ),
        "n9776YXx.iwnbiisNW7e0xkidysJZOnq",
        4_041_288,
        "704536b2779011c1a729c927ae30e39ea9c90c38557836bbe969499917243d69",
    ),
    RawObject(
        "val_1.json",
        (
            "raw/taxonomy/"
            "Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
            "upstream/annotations/extracted/val_1.json"
        ),
        "AGjBAZ2W4o1UNFHJm_6Tce3uCWiHz4Hn",
        1_910_790,
        "466aaccb9ebe45c6db4c98488a4ddbeb5b22faffe62e1bbce81222c14fc29e1c",
    ),
    RawObject(
        "val_2.json",
        (
            "raw/taxonomy/"
            "Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
            "upstream/annotations/extracted/val_2.json"
        ),
        "ohBPRMV3V5_Y6jDjtvbhjfP_f4GC_nBs",
        1_727_037,
        "08fe56568bc92dd02a6150fe1094457a5f2ac72975b8778a922bc9a65aa7f0e9",
    ),
)

_PART_SIZES = (
    5_368_709_120,
    5_368_709_120,
    5_368_709_120,
    5_368_709_120,
    5_368_709_120,
    5_368_709_120,
    5_368_709_120,
    4_401_192_960,
)
_PART_HASHES = (
    "cb6ef6065e148e4474a933b7b8fe99d32fd83bcb0ce7b5c0db6be814c414e6de",
    "898b739030dd358ff2cfa1efbc41becda6995a84db5d6ec43f979dd7eea7ea36",
    "61d6b89c8a8332ea7c79a49848eca7053a2822086e8b36f4d9152fa4c81c3c16",
    "625ad53d4c65e82fc1d8fc1d9d0c72b051d982b7da070d1fad3f5f616f6179b2",
    "6b2fd3e8161417ae6c38c2a3d95c39048c0ab65ee6b1318c6b413e11535300c3",
    "c7e05a67c455b7c55cd364e65e4b47e10faba23e0372b777105243712a926069",
    "337d10d13afe293f0a4d9c3181c5c77934c2619a31351926eec3a1d0b54c6896",
    "3b09f19c849cc90c23e83c919af12436a357eb6bea431b4fa19d5b978ab383fe",
)
_PART_VERSIONS = (
    "_QyCMWks84hbVOVRpAkBUmHE_7wKv_2X",
    "J1UJDzaiDDdwDw4YOp4Oa22Rqkmf79Hi",
    "PCgkcb_hEHyAcB7QBzQP538GPaNK.K9t",
    "yDg2MXEQx3qIWihy0agWCvgPUWH1nL6l",
    "dGmxqjIKCtHIlA2vhWz5d6Ugghj0us2R",
    "GhoWZnzCPmhNrQzJWfdjAL1CPnck9hOg",
    "lYXrodeWhVdU7XpD_L_n9ndNsWTvC9CB",
    "ragUav8CY2NQIuOKftullWDv_s0UP9Tm",
)
VIDEO_PARTS = tuple(
    RawObject(
        f"ActivityNet_Videos.tar.part-{index:03d}",
        (
            "raw/taxonomy/"
            "Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
            f"upstream/video-mirror/{LEGACY_MIRROR_REVISION}/"
            f"ActivityNet_Videos.tar.part-{index:03d}"
        ),
        _PART_VERSIONS[index],
        _PART_SIZES[index],
        _PART_HASHES[index],
    )
    for index in range(8)
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_345"
    task_name: str = "activitynet_caption_guided_event_clip_extraction"
    pipeline_version: str = "0.4.0"
    source_dataset: str = "ActivityNet Captions"
    raw_s3_prefix: str = RAW_PREFIX
    prompt_prefix: str = PROMPT_PREFIX
    expected_annotation_rows: int = 71_957
    expected_annotated_videos: int = 14_926
    expected_raw_tar_videos: int = 14_950
    expected_unannotated_tar_videos: int = 24
    minimum_source_fps: int = 12
    output_fps: int = 12
    source_quality_revision: str = SOURCE_QUALITY_REVISION
    source_quality_metadata_sha256: str = SOURCE_QUALITY_METADATA_SHA256
    source_quality_available_annotated_videos: int = 11_898
    source_quality_missing_annotated_videos: int = 3_028
    duration_tolerance_seconds: float = 0.75
    minimum_source_duration_seconds: float = 5.0
    maximum_source_duration_seconds: float = 600.0
    minimum_target_duration_seconds: float = 2.0
    maximum_target_duration_seconds: float = 120.0
    maximum_target_coverage_ratio: float = 0.85
    minimum_target_frames: int = 24
    inventory_workers: int = 2
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_crf: int = 18
    video_preset: str = "medium"
    video_threads: int = 1

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_345",
            "activitynet_caption_guided_event_clip_extraction",
        ):
            raise ValueError("Task 345 identity is frozen")
        if self.pipeline_version != "0.4.0":
            raise ValueError("Task 345 remediated pipeline version is frozen")
        if self.prompt_prefix != PROMPT_PREFIX or not self.prompt_prefix.endswith(" "):
            raise ValueError("Task 345 Prompt prefix is frozen")
        if (
            self.expected_annotation_rows,
            self.expected_annotated_videos,
            self.expected_raw_tar_videos,
            self.expected_unannotated_tar_videos,
        ) != (
            71_957,
            14_926,
            14_950,
            24,
        ):
            raise ValueError("Task 345 Raw annotation census is frozen")
        if (
            self.minimum_source_fps,
            self.output_fps,
            self.duration_tolerance_seconds,
            self.minimum_source_duration_seconds,
            self.maximum_source_duration_seconds,
            self.minimum_target_duration_seconds,
            self.maximum_target_duration_seconds,
            self.maximum_target_coverage_ratio,
            self.minimum_target_frames,
            self.inventory_workers,
        ) != (12, 12, 0.75, 5.0, 600.0, 2.0, 120.0, 0.85, 24, 2):
            raise ValueError("Task 345 temporal eligibility policy is frozen")
        if (
            self.source_quality_revision != SOURCE_QUALITY_REVISION
            or self.source_quality_metadata_sha256 != SOURCE_QUALITY_METADATA_SHA256
            or self.source_quality_available_annotated_videos != 11_898
            or self.source_quality_missing_annotated_videos != 3_028
        ):
            raise ValueError("Task 345 source-quality coverage identity is frozen")
        if (
            self.video_codec,
            self.video_pixel_format,
            self.video_crf,
            self.video_preset,
            self.video_threads,
        ) != ("libx264", "yuv420p", 18, "medium", 1):
            raise ValueError("Task 345 output media policy is frozen")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
