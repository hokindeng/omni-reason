"""Frozen configuration for Task 669."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any

PROMPT = ("Identify the publisher action class shown in this thermal segment. Return the "
          "same segment with a separate right-side panel showing the audited publisher "
          "action label, while preserving every provided frame.")
PUBLISHER_LABELS = (
    "calling", "climbing stairs", "crouching", "closing door", "opening door",
    "drinking", "holding umbrella", "jumping", "lifting", "photographing",
    "picking up object", "pouring", "pushing", "taking off coat", "putting on coat",
    "running", "searching", "sitting", "clapping", "sleeping", "squatting",
    "standing", "turning", "typing", "using smartphone", "walking", "waving",
)

@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_669"
    task_name: str = "darkact_thermal_action_label_panel"
    pipeline_version: str = "0.1.0"
    source_dataset: str = "DarkAct"
    source_revision: str = "a4883ae0e104080bcb5adbb6441e1dfad6899c04"
    source_archive_sha256: str = "e943bfeee11943eedb225a79e9dc9c86c8504078625895e31bfefd916a837f8d"
    source_archive_size_bytes: int = 621_280_386
    expected_train_candidates: int = 8_769
    expected_classes: int = 27
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    input_crf: int = 0
    target_crf: int = 0
    encoder_preset: str = "medium"
    panel_width: int = 240
    center_crop_threshold_seconds: float = 12.0
    center_crop_duration_seconds: float = 6.0
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name) != ("Task_669", "darkact_thermal_action_label_panel"):
            raise ValueError("Task 669 identity is frozen")
        if (self.expected_train_candidates, self.expected_classes) != (8_769, 27):
            raise ValueError("Task 669 public train census is frozen")
        if len(PUBLISHER_LABELS) != self.expected_classes:
            raise ValueError("Task 669 label mapping must contain 27 classes")
        if self.panel_width != 240 or self.video_pixel_format != "yuv420p":
            raise ValueError("Task 669 panel/media contract is frozen")
        if (self.center_crop_threshold_seconds, self.center_crop_duration_seconds) != (12.0, 6.0):
            raise ValueError("Task 669 temporal selection contract is frozen")
        if not 0 <= self.target_crf <= self.input_crf <= 51:
            raise ValueError("Task 669 CRF values are invalid")
        if self.prompt != PROMPT or self.prompt.endswith("\n"):
            raise ValueError("Task 669 Prompt bytes are frozen without a newline")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def source_uri(self, thermal_path: str) -> str:
        if not thermal_path.startswith("Thermal/") or ".." in thermal_path:
            raise ValueError("thermal path is outside the frozen archive layout")
        return ("generator://huggingface/SheFeelsLonely/DarkAct/"
                f"{self.source_revision}/darkact_datasets.zip/ARIM_v1/videos/{thermal_path}")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
