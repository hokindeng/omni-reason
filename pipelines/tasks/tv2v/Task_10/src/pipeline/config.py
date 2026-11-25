"""Stable Task 10 paths and rendering parameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_10"
    task_name: str = "sports_analysis"
    raw_uri: str = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_10_sports_analysis_data-pipeline"
    final_uri: str = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_10_sports_analysis"
    region: str = "us-east-2"
    width: int = 960
    max_frames: int = 120
    skillcorner_fps: int = 10
    pipeline_version: str = "4.0.0"

    def sample_id(self, index: int) -> str:
        if index < 0:
            raise ValueError("sample index must be non-negative")
        return f"{self.task_id}_{self.task_name}_{index:09d}"


DEFAULT_CONFIG = PipelineConfig()
