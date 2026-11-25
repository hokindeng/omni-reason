"""Frozen configuration for Task 365."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PROMPT = (
    "Identify the fine-grained human-object action shown in this clip. Return "
    "the same complete video with a compact action label in the top-left "
    "corner throughout, while keeping all other visible content and the full "
    "timeline unchanged."
)


@dataclass(frozen=True)
class ExcludedSourceCandidate:
    """One exact pre-filter source candidate excluded by the Owner."""

    source_index: int
    split: str
    video_id: str
    class_id: int
    label: str
    template: str
    placeholders: tuple[str, ...]
    reason: str = "action-label-exceeds-four-line-card-limit"

    def manifest_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["placeholders"] = list(self.placeholders)
        return value


EXCLUDED_SOURCE_CANDIDATES = (
    ExcludedSourceCandidate(
        source_index=60_435,
        split="train",
        video_id="79173",
        class_id=103,
        label=(
            'putting "putting a watch next to a glass bottle but not leaving it '
            'there" and "putting a watch next to a glass bottle but not leaving '
            'it there" on the table'
        ),
        template="Putting [something] and [something] on the table",
        placeholders=(
            '"putting a watch next to a glass bottle but not leaving it there"',
            '"putting a watch next to a glass bottle but not leaving it there"',
        ),
    ),
    ExcludedSourceCandidate(
        source_index=88_852,
        split="train",
        video_id="116301",
        class_id=25,
        label=(
            "lifting a surface with mosquito repellent machine on it but not "
            "enough for it to slide down"
        ),
        template=(
            "Lifting a surface with [something] on it but not enough for it to "
            "slide down"
        ),
        placeholders=("mosquito repellent machine",),
    ),
    ExcludedSourceCandidate(
        source_index=154_462,
        split="train",
        video_id="201947",
        class_id=13,
        label=(
            "failing to put a metal container into a small plastic container "
            "because the metal container doesn't fit does not fit"
        ),
        template=(
            "Failing to put [something] into [something] because [something] "
            "does not fit"
        ),
        placeholders=(
            "a metal container",
            "a small plastic container",
            "the metal container doesn't fit",
        ),
    ),
    ExcludedSourceCandidate(
        source_index=187_866,
        split="validation",
        video_id="168331",
        class_id=110,
        label=(
            "putting chewing gums on the edge of a jbl so it is not supported "
            "and falls down"
        ),
        template=(
            "Putting [something] on the edge of [something] so it is not "
            "supported and falls down"
        ),
        placeholders=("chewing gums", "a jbl"),
    ),
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_365"
    task_name: str = "clip_action_recognition_overlay"
    pipeline_version: str = "0.1.2"
    source_dataset: str = "Something-Something V2"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/2026-08-28_tv2v-rv2v-candidates/"
        "06_Something-Something-V2/"
    )
    extracted_video_s3_subprefix: str = (
        "extracted/videos/20bn-something-something-v2/"
    )
    extracted_annotation_s3_subprefix: str = "extracted/labels/labels/"
    expected_train_source_records: int = 168_913
    expected_validation_source_records: int = 24_777
    expected_source_candidates: int = 193_690
    expected_train_candidates: int = 168_910
    expected_validation_candidates: int = 24_776
    expected_full_candidates: int = 193_686
    expected_excluded_candidates: int = 4
    expected_templates: int = 174
    output_fps: int = 12
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    input_crf: int = 12
    target_crf: int = 0
    encoder_preset: str = "medium"
    card_title: str = "ACTION"
    card_background_rgba: tuple[int, int, int, int] = (5, 10, 17, 210)
    card_accent_rgba: tuple[int, int, int, int] = (0, 215, 255, 255)
    card_text_rgba: tuple[int, int, int, int] = (255, 255, 255, 255)
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_365",
            "clip_action_recognition_overlay",
        ):
            raise ValueError("Task 365 identity is frozen")
        if self.pipeline_version != "0.1.2":
            raise ValueError("Task 365 pipeline version is frozen")
        if (
            self.expected_train_source_records,
            self.expected_validation_source_records,
            self.expected_source_candidates,
            self.expected_train_candidates,
            self.expected_validation_candidates,
            self.expected_full_candidates,
            self.expected_excluded_candidates,
            self.expected_templates,
        ) != (168_913, 24_777, 193_690, 168_910, 24_776, 193_686, 4, 174):
            raise ValueError("Task 365 source census is frozen")
        if self.expected_source_candidates != (
            self.expected_train_source_records
            + self.expected_validation_source_records
        ):
            raise ValueError("Task 365 source count must equal train + validation")
        if self.expected_full_candidates != (
            self.expected_train_candidates + self.expected_validation_candidates
        ):
            raise ValueError("Task 365 Full count must equal train + validation")
        if self.expected_source_candidates != (
            self.expected_full_candidates + self.expected_excluded_candidates
        ):
            raise ValueError("Task 365 source count must equal accepted + excluded")
        if len(EXCLUDED_SOURCE_CANDIDATES) != self.expected_excluded_candidates:
            raise ValueError("Task 365 exclusion count differs from frozen policy")
        if (
            self.output_fps,
            self.video_codec,
            self.video_pixel_format,
            self.video_threads,
        ) != (12, "libx264", "yuv420p", 1):
            raise ValueError("Task 365 media contract is frozen")
        if not 0 <= self.target_crf <= self.input_crf <= 51:
            raise ValueError("Task 365 CRF values are invalid")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 365 Prompt bytes are frozen without a newline")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def source_video_uri(self, video_id: str) -> str:
        if not video_id.isdigit() or int(video_id) <= 0:
            raise ValueError("source video ID must be a positive integer string")
        return f"{self.raw_s3_prefix}{self.extracted_video_s3_subprefix}{video_id}.webm"

    def annotation_uri(self, name: str) -> str:
        if name not in {"labels.json", "train.json", "validation.json"}:
            raise ValueError("annotation name is outside the frozen source set")
        return f"{self.raw_s3_prefix}{self.extracted_annotation_s3_subprefix}{name}"

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
