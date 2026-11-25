"""Frozen identity, source subset, and rendering configuration for Task 658."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SourceShard:
    name: str
    size_bytes: int
    sha256: str


SOURCE_SHARDS = (
    SourceShard(
        "sav_000.tar",
        8_100_894_720,
        "3187c495f5d44fdb4daba9fc617e58fbf24ca95de99085245d0175ae8eace1e5",
    ),
    SourceShard(
        "sav_001.tar",
        8_373_258_240,
        "09ffae44c756ac3a309a2d0d9169cb53e4e42b17e032fb271b75012709917c56",
    ),
    SourceShard(
        "sav_002.tar",
        8_509_286_400,
        "534c32fa2fac6db60f90604f85dd3c65407eba4064eb9d2b32f0d4a0c6c34d3e",
    ),
    SourceShard(
        "sav_003.tar",
        8_829_665_280,
        "76b0e245a1acd35a0c5004f03b221657a4a78ffdfa2eff0b17838333f4904795",
    ),
    SourceShard(
        "sav_004.tar",
        8_512_399_360,
        "b167c45844e8f125d36f80296fe828609206d9160af8940e1810635bdfab118e",
    ),
    SourceShard(
        "sav_005.tar",
        8_353_904_640,
        "b771390a07a518a3162ee1b493eb0654f16a27914273c95206c6e62f84c4d9bb",
    ),
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_658"
    task_name: str = "temporal_focus_breathing_correction"
    pipeline_version: str = "0.2.0"
    source_dataset: str = "Segment Anything Video (SA-V)"
    source_split: str = "train"
    source_license: str = "CC BY 4.0"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_658_temporal_focus_breathing_correction_data-pipeline/"
    )
    final_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
        "Task_658_temporal_focus_breathing_correction/"
    )
    window_frames: int = 96
    fps: int = 24
    max_output_long_edge: int = 768
    breathing_amplitudes_percent: tuple[int, ...] = (12, 16, 20, 24)
    breathing_cycles: int = 1
    expected_final_samples: int = 3_200
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_crf: int = 18
    video_preset: str = "medium"
    video_threads: int = 1

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_658",
            "temporal_focus_breathing_correction",
        ):
            raise ValueError("Task 658 identity is frozen")
        if (self.window_frames, self.fps, self.max_output_long_edge) != (96, 24, 768):
            raise ValueError("Task 658 temporal/output parameters are frozen")
        if self.breathing_amplitudes_percent != (12, 16, 20, 24):
            raise ValueError("Task 658 breathing amplitude strata are frozen")
        if self.breathing_cycles != 1 or self.expected_final_samples != 3_200:
            raise ValueError("Task 658 cycle/count parameters are frozen")
        if (
            self.video_codec,
            self.video_pixel_format,
            self.video_crf,
            self.video_preset,
            self.video_threads,
        ) != ("libx264", "yuv420p", 18, "medium", 1):
            raise ValueError("Task 658 media parameters are frozen")
        if len(SOURCE_SHARDS) != 6 or sum(
            item.size_bytes for item in SOURCE_SHARDS
        ) != 50_679_408_640:
            raise ValueError("Task 658 source subset identity is frozen")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def sample_id(self, candidate_index: int) -> str:
        if not isinstance(candidate_index, int) or candidate_index < 0:
            raise ValueError("candidate index must be a non-negative integer")
        return f"{self.sample_prefix}_{candidate_index:09d}"

    def amplitude_percent(self, candidate_index: int) -> int:
        if candidate_index < 0:
            raise ValueError("candidate index must be non-negative")
        return self.breathing_amplitudes_percent[
            candidate_index % len(self.breathing_amplitudes_percent)
        ]

    def prompt(self) -> str:
        value = (
            "Correct only the focus-breathing scale pulsation in this video. "
            "Keep the composition stable at the tightest field of view while preserving "
            "the original subject motion, camera motion, timing, colors, and all other content."
        )
        if value.endswith("\n"):
            raise ValueError("Prompt must not end with a newline")
        return value

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        value = asdict(self)
        value["source_shards"] = [asdict(item) for item in SOURCE_SHARDS]
        return value


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
