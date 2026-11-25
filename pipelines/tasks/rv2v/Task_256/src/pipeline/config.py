"""Frozen task-wide contract for Task 256."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

PROMPT = (
    "Identify the lane structure of the road in the driving video. In every frame, "
    "draw each lane centerline in a consistent color, and mark lane connectivity with "
    "short arrows from the end of each lane to the start of its successor lane. Keep "
    "the same color for the same lane across frames and keep everything else in the "
    "video unchanged."
)

REFERENCE_FRAME_ROLES = ("start", "middle", "end")
REFERENCE_PATHS = tuple(
    f"reference/annotated_frame_{index:02d}_{role}.png"
    for index, role in enumerate(REFERENCE_FRAME_ROLES)
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_256"
    task_name: str = "lane_topology_annotation"
    modality: str = "rv2v"
    pipeline_version: str = "2.1.0"
    source_dataset: str = "OpenLane-V2 subset_A (Argoverse 2 Sensor Dataset)"
    upstream_repository: str = "https://github.com/OpenDriveLab/OpenLane-V2"
    upstream_revision: str = "d54a0dd12e1c33165571b864cf789bc93e240011"
    annotation_archive_name: str = "OpenLane-V2_subset_A_info-ls.tar"
    annotation_archive_bytes: int = 252_265_879
    annotation_archive_md5: str = "1c1f9d49ecd47d6bc5bf093f38fb68c9"
    annotation_archive_sha256: str = (
        "902754cade6bbdc166d197770af81313d3ad610ec71bb8f1fd5951fda77a879c"
    )
    annotation_archive_raw_version_id: str = "ZSfD3kcU7b8cnBbWP4xmzSvPiAUmhWFU"
    annotation_archive_raw_etag: str = "1c1f9d49ecd47d6bc5bf093f38fb68c9"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_256_lane_topology_annotation_data-pipeline/"
    )
    validation_s3_root: str = (
        "s3://__OMNI_RV2V_BUCKET__/validation/Task_256_lane_topology_annotation/runs/"
    )
    final_s3_prefix: str = (
        "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_256_lane_topology_annotation/"
    )
    source_scene_count: int = 1_000
    annotated_scene_count: int = 850
    train_scene_count: int = 700
    validation_scene_count: int = 150
    test_scene_count: int = 150
    annotated_frame_count: int = 27_283
    camera_name: str = "ring_front_center"
    source_camera_fps: float = 20.0
    output_fps: float = 10.0
    camera_cadence_tolerance_ns: int = 5_000
    output_width: int = 512
    output_height: int = 676
    resize_filter: str = "PIL-LANCZOS"
    frame_decimation_step: int = 2
    frame_decimation_phase: int = 0
    minimum_clip_frames: int = 50
    maximum_clip_frames: int = 80
    annotation_rate_hz: float = 2.0
    maximum_annotation_distance_ns: int = 300_000_000
    maximum_pose_bracket_ns: int = 20_000_000
    roi_x_min_m: float = -50.0
    roi_x_max_m: float = 50.0
    roi_y_min_m: float = -25.0
    roi_y_max_m: float = 25.0
    camera_near_plane_m: float = 1.0
    ignore_distortion: bool = True
    centerline_thickness_px: int = 3
    arrow_thickness_px: int = 3
    arrow_length_m: float = 2.0
    arrow_tip_length_fraction: float = 0.32
    coincident_endpoint_threshold_m: float = 0.25
    input_video_codec: str = "libx264"
    target_video_codec: str = "libx264"
    writer_pixel_format: str = "yuv444p"
    decoded_pixel_format: str = "yuv444p"
    video_color_range: str = "tv"
    video_color_space: str = "bt709"
    video_color_transfer: str = "iec61966-2-1"
    video_color_primaries: str = "bt709"
    raw_roundtrip_max_abs_channel_error: int = 2
    video_crf: int = 0
    video_preset: str = "medium"
    video_threads: int = 1
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            "Task_256",
            "lane_topology_annotation",
            "rv2v",
        ):
            raise ValueError("Task 256 identity is frozen")
        if self.prompt.encode("utf-8") != PROMPT.encode("utf-8"):
            raise ValueError("Task 256 Prompt bytes are frozen")
        if self.prompt.endswith("\n") or "\r" in self.prompt:
            raise ValueError("Task 256 Prompt must not contain a line ending")
        if self.pipeline_version != "2.1.0":
            raise ValueError("Task 256 pipeline version is frozen")
        if (
            self.source_scene_count,
            self.annotated_scene_count,
            self.train_scene_count,
            self.validation_scene_count,
            self.test_scene_count,
            self.annotated_frame_count,
        ) != (1_000, 850, 700, 150, 150, 27_283):
            raise ValueError("OpenLane-V2 subset_A population is frozen")
        if (
            self.source_camera_fps,
            self.output_fps,
            self.frame_decimation_step,
            self.frame_decimation_phase,
        ) != (20.0, 10.0, 2, 0):
            raise ValueError("20 Hz to 10 FPS decimation is frozen")
        if self.camera_cadence_tolerance_ns != 5_000:
            raise ValueError("5 microsecond AV2 camera cadence tolerance is frozen")
        if (self.minimum_clip_frames, self.maximum_clip_frames) != (50, 80):
            raise ValueError("5--8 second clip bounds are frozen")
        if (self.output_width, self.output_height, self.resize_filter) != (
            512,
            676,
            "PIL-LANCZOS",
        ):
            raise ValueError("Task 256 standardized media geometry is frozen")
        if not (
            self.roi_x_min_m == -50.0
            and self.roi_x_max_m == 50.0
            and self.roi_y_min_m == -25.0
            and self.roi_y_max_m == 25.0
        ):
            raise ValueError("OpenLane-V2 annotation ROI is frozen")
        if not self.ignore_distortion:
            raise ValueError("official OpenLane-V2 pinhole projection is frozen")
        if (
            self.input_video_codec,
            self.target_video_codec,
            self.writer_pixel_format,
            self.decoded_pixel_format,
            self.video_color_range,
            self.video_color_space,
            self.video_color_transfer,
            self.video_color_primaries,
            self.raw_roundtrip_max_abs_channel_error,
            self.video_crf,
            self.video_threads,
        ) != (
            "libx264",
            "libx264",
            "yuv444p",
            "yuv444p",
            "tv",
            "bt709",
            "iec61966-2-1",
            "bt709",
            2,
            0,
            1,
        ):
            raise ValueError("browser-safe lossless BT.709 packaging is frozen")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(
            self.manifest_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
