"""Stable Task 234 candidate model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PipelineConfig, normalize_action_description


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    video_id: str
    official_filled_label: str
    official_template: str
    placeholders: tuple[str, ...]
    video_path: Path

    @property
    def sample_id(self) -> str:
        return f"Task_234_action_conditioned_continuation_{self.index:09d}"

    @property
    def action_description(self) -> str:
        return normalize_action_description(self.official_filled_label)

    def source_uri(self, config: PipelineConfig) -> str:
        return f"{config.raw_s3_prefix}videos/{self.video_id}.webm"

    def inventory_record(self) -> dict[str, object]:
        return {
            "candidate_index": self.index,
            "sample_id": self.sample_id,
            "split": self.split,
            "video_id": self.video_id,
            "official_filled_label": self.official_filled_label,
            "action_description": self.action_description,
            "official_template": self.official_template,
            "placeholders": list(self.placeholders),
        }
