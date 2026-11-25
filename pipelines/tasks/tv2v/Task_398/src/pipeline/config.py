"""Frozen Task 398 configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass


PROMPT = (
    "Assess the overall perceptual visual quality of this video. Return the same "
    "complete video with the official 0–100 human quality score and a matching "
    "quality gauge displayed in the top-left corner, while keeping the timeline "
    "and all other visible content unchanged."
)
MIRROR_REVISION = "7cebd238a801a95d380303a0895e34e863c890bf"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_398_perceptual_video_quality_score_visualization_data-pipeline"
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_398"
    task_name: str = "perceptual_video_quality_score_visualization"
    dataset: str = "LIVE Large-Scale Social Video Quality (LSVQ)"
    pipeline_version: str = "0.1.9"
    prompt: str = PROMPT
    crf_input: int = 18
    crf_target: int = 0
    preset: str = "fast"
    encoding_threads: int = 4
    expected_train_test_rows: int = 35_238
    expected_1080p_rows: int = 3_573
    min_panel_width: int = 144
    min_panel_height: int = 45

    def validate(self) -> None:
        if self.task_id != "Task_398" or self.task_name != (
            "perceptual_video_quality_score_visualization"
        ):
            raise ValueError("Task 398 identity is frozen")
        if not self.prompt or "0–100" not in self.prompt:
            raise ValueError("Prompt is missing the frozen score-scale request")
        if not (0 <= self.crf_input <= 51 and self.crf_target == 0):
            raise ValueError("encoding quality configuration is invalid")
        if self.preset != "fast" or self.encoding_threads != 4:
            raise ValueError("formal encoding performance profile is invalid")
        if self.min_panel_width < 144 or self.min_panel_height < 45:
            raise ValueError("score-panel legibility floor is too small")

    def score_panel_dimensions(self, width: int, height: int) -> tuple[int, int]:
        """Return the same even proportional dimensions used by the renderer."""
        margin = max(2, 2 * round(width * 0.0125 / 2))
        panel_width = 2 * round(width * 0.30 / 2)
        # H.264/yuv420p requires even dimensions. Round the proportional height
        # upward so the accepted 144x45 legibility boundary becomes 144x46
        # instead of silently falling below the declared minimum.
        panel_height = 2 * math.ceil(panel_width / 3.2 / 2)
        if panel_height > height - 2 * margin:
            panel_height = 2 * ((height - 2 * margin) // 2)
            panel_width = 2 * math.floor(panel_height * 3.2 / 2)
        return panel_width, panel_height

    def supports_legible_score_panel(self, width: int, height: int) -> bool:
        panel_width, panel_height = self.score_panel_dimensions(width, height)
        return (
            panel_width >= self.min_panel_width
            and panel_height >= self.min_panel_height
        )

    def archive_uri(self, source_name: str) -> str:
        archive = source_name.split("/", 1)[0]
        return f"{RAW_PREFIX}/mirror/{MIRROR_REVISION}/{archive}.tar.gz"


DEFAULT_CONFIG = PipelineConfig()
