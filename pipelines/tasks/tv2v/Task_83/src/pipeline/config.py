from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_83"
TASK_NAME = "fire_smoke_spread_evolution"
DATASET = "HPWREN FIgLib"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_83_fire_smoke_spread_evolution_data-pipeline/FIgLib"
)
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_83_fire_smoke_spread_evolution"
RAW_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_83_fire_smoke_spread_evolution_data-pipeline/FIgLib")
OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/local/Task_83_fire_smoke_spread_evolution")
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "config" / "onset_manifest.json"
PIPELINE_VERSION = "1.3.1"
DEFAULT_PROMPT = (
    "Continue the fixed-camera wildfire video, showing how the visible smoke plume spreads "
    "and evolves."
)


@dataclass(frozen=True)
class PipelineConfig:
    source_observations_per_half: int = 6
    source_interval_seconds: int = 60
    output_frames_per_observation: int = 15
    output_fps: int = 30
    output_width: int = 1024
    output_height: int = 768
    crf: int = 20
    preset: str = "slow"

    def __post_init__(self) -> None:
        if self.source_observations_per_half <= 0:
            raise ValueError("source_observations_per_half must be positive")
        if self.source_interval_seconds <= 0:
            raise ValueError("source_interval_seconds must be positive")
        if self.output_frames_per_observation <= 0:
            raise ValueError("output_frames_per_observation must be positive")
        if self.output_fps <= 0:
            raise ValueError("output_fps must be positive")
        if self.output_width <= 0 or self.output_height <= 0:
            raise ValueError("output dimensions must be positive")
        if self.output_width % 2 or self.output_height % 2:
            raise ValueError("output dimensions must be even for yuv420p")
    @property
    def total_source_observations(self) -> int:
        return 2 * self.source_observations_per_half

    @property
    def half_output_frames(self) -> int:
        return self.source_observations_per_half * self.output_frames_per_observation

    @property
    def total_output_frames(self) -> int:
        return 2 * self.half_output_frames
