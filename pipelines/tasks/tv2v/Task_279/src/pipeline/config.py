"""Frozen identity, source, media, and working-assumption contract."""

from __future__ import annotations

from dataclasses import dataclass


SAMPLED_FRAME_MAPPING: tuple[int, ...] = (
    0, 15, 31, 47, 63, 79, 95, 111, 127, 143, 159, 175, 191, 207,
    223, 239, 255, 271, 287, 303, 319, 335, 351, 367, 383, 399,
    415, 431, 447, 463, 479, 495, 511, 526, 542, 558, 574, 590, 606,
    622, 638, 654, 670, 686, 702, 718, 734, 750, 766, 782, 798, 814,
    830, 846, 862, 878, 894, 910, 926, 942, 958, 974, 990, 1006,
    1022, 1038,
)

PRIVACY_BLACKLIST_SAMPLED_HALF_OPEN = ((32, 48),)
PRIVACY_BLACKLIST_RAW_HALF_OPEN = ((500, 766),)
WORKING_ASSUMPTIONS = (
    "master is the teleoperation control side",
    "puppet is the physical robot side",
    "puppet aligned arm positions are robot joint_position state",
    "the three camera streams at one episode index are synchronized views",
    "repeated camera payloads are aligned hold-last observations",
)

PROMPT_TEMPLATE = (
    "Continue the synchronized front-left-right robot video directly from the "
    "final visible robot pose. Generate the immediate next motion toward this "
    "operation: {instruction} Preserve the front-left-right camera layout."
)
UPSTREAM_INSTRUCTION = (
    "Grab the blue tray from the left conveyor belt and place it in the vacant "
    "position on the right shelf."
)
MODEL_VISIBLE_OPERATION = (
    "Grab the tray from the left conveyor belt and place it in the vacant "
    "position on the right shelf."
)
INSTRUCTION_NORMALIZATION = "remove-visually-contradicted-upstream-color-token-v1"

EMBEDDED_INSTRUCTION_GROUP = "/metadata"
EMBEDDED_INSTRUCTION_ATTRIBUTE = "language_instruction"
SIDECAR_INSTRUCTION_FIELD = "meta.instruction"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_279_multiview_state_conditioned_robot_operation_continuation_data-pipeline/"
)
VALIDATION_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_279_multiview_state_conditioned_robot_operation_continuation/"
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_279"
    task_name: str = "multiview_state_conditioned_robot_operation_continuation"
    pipeline_version: str = "0.4.0"
    source_dataset: str = "RoboMIND2.0-Agilex-mobile"
    source_split: str = "success_episodes"
    source_repository: str = "X-Humanoid/RoboMIND2.0-Agilex-mobile"
    source_revision: str = "d4869e71d3f01c8872da04a4a4837d68016fdf8e"
    source_relative_path: str = (
        "data/agilex_mobile/grab_blue_tray_and_place_on_right_shelf/"
        "success_episodes/1010_103730/data/trajectory.hdf5"
    )
    annotation_relative_path: str = (
        "agilex_mobile/grab_blue_tray_and_place_on_right_shelf/"
        "success_episodes/1010_103730/data/trajectory.hdf5"
    )
    episode_id: str = "grab_blue_tray_and_place_on_right_shelf_000070"
    expected_size_bytes: int = 290_675_441
    expected_sha256: str = (
        "3f9b9b170c74a9307ac9e55842286202ded61dc764b9557c57b09f3d37ed650d"
    )
    expected_annotation_size_bytes: int = 691_582
    expected_annotation_sha256: str = (
        "3e66853a0ff7799b30419db54af60163e1b03ce4611d5a5794a2ef26ed167bfe"
    )
    trajectory_length: int = 1_039
    sampled_frame_mapping: tuple[int, ...] = SAMPLED_FRAME_MAPPING
    expected_segment_ranges: tuple[tuple[int, int], ...] = (
        (9, 25),
        (26, 53),
        (54, 65),
    )
    annotation_fps: float = 3.0
    output_fps: float = 30.0
    tile_width: int = 640
    tile_height: int = 480
    ordered_views: tuple[str, ...] = (
        "camera_front",
        "camera_left",
        "camera_right",
    )
    state_left_path: str = "puppet/arm_left_position_align/data"
    state_right_path: str = "puppet/arm_right_position_align/data"
    embedded_instruction_group: str = EMBEDDED_INSTRUCTION_GROUP
    embedded_instruction_attribute: str = EMBEDDED_INSTRUCTION_ATTRIBUTE
    sidecar_instruction_field: str = SIDECAR_INSTRUCTION_FIELD
    assumption_contract_id: str = "robomind2-agilex-working-v1"
    raw_s3_prefix: str = RAW_S3_PREFIX
    validation_s3_prefix: str = VALIDATION_S3_PREFIX
    privacy_excluded_sampled_ranges: tuple[tuple[int, int], ...] = (
        PRIVACY_BLACKLIST_SAMPLED_HALF_OPEN
    )
    privacy_excluded_raw_ranges: tuple[tuple[int, int], ...] = (
        PRIVACY_BLACKLIST_RAW_HALF_OPEN
    )
    privacy_disposition: str = "one-episode-window-screened"

    @property
    def mosaic_width(self) -> int:
        return self.tile_width * len(self.ordered_views)

    @property
    def mosaic_height(self) -> int:
        return self.tile_height

    @property
    def planned_source_uri(self) -> str:
        return f"{self.raw_s3_prefix}{self.trajectory_raw_relative_path}"

    @property
    def trajectory_raw_relative_path(self) -> str:
        return (
            f"{self.source_repository}/{self.source_revision}/"
            f"{self.source_relative_path}"
        )

    @property
    def annotation_raw_relative_path(self) -> str:
        return (
            f"_annotations/{self.expected_annotation_sha256}/"
            f"{self.source_dataset}.json"
        )

    @property
    def planned_annotation_uri(self) -> str:
        return f"{self.raw_s3_prefix}{self.annotation_raw_relative_path}"

    def validate(self) -> None:
        if self.task_id != "Task_279" or not self.task_name:
            raise ValueError("invalid frozen Task identity")
        if len(self.ordered_views) != 3 or len(set(self.ordered_views)) != 3:
            raise ValueError("Task 279 requires exactly three ordered views")
        if min(self.output_fps, self.tile_width, self.tile_height) <= 0:
            raise ValueError("invalid media configuration")
        if self.pipeline_version != "0.4.0":
            raise ValueError("Task 279 pipeline version is frozen at 0.4.0")
        if self.annotation_fps != 3.0 or self.output_fps != 30.0:
            raise ValueError("Task 279 requires 3 Hz annotations and 30 FPS visual output")
        if (
            self.embedded_instruction_group,
            self.embedded_instruction_attribute,
            self.sidecar_instruction_field,
        ) != (
            EMBEDDED_INSTRUCTION_GROUP,
            EMBEDDED_INSTRUCTION_ATTRIBUTE,
            SIDECAR_INSTRUCTION_FIELD,
        ):
            raise ValueError("Task 279 instruction provenance fields are frozen")
        if self.raw_s3_prefix != RAW_S3_PREFIX:
            raise ValueError(
                "Task 279 Raw prefix must be the canonical data-pipeline prefix"
            )
        if self.validation_s3_prefix != VALIDATION_S3_PREFIX:
            raise ValueError("Task 279 Validation prefix is not canonical")
        mapping = self.sampled_frame_mapping
        if (
            not mapping
            or mapping[0] != 0
            or mapping[-1] != self.trajectory_length - 1
            or any(right <= left for left, right in zip(mapping, mapping[1:]))
        ):
            raise ValueError("sampled mapping is invalid")
        if any(
            start < 0 or end < start or end >= len(mapping)
            for start, end in self.expected_segment_ranges
        ):
            raise ValueError("segment ranges are invalid")


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
