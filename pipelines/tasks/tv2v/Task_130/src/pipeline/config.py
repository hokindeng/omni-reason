from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_130"
TASK_NAME = "video_motion_deblurring"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
SOURCE_GOPRO = "GoPro Large"
SOURCE_BSD = "Beam-Splitter Deblurring Dataset"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_130_video_motion_deblurring_data-pipeline"
)
PROMPT = (
    "Remove motion blur from this video and restore a sharp video. Preserve the original scene "
    "content, camera trajectory, subject motion, frame order, timing, framing, resolution, colors, "
    "textures, and illumination; do not stabilize, crop, recolor, retime, add, or remove anything."
)
PIPELINE_VERSION = "1.0.0-gate-b"
REGION = "us-east-2"
FPS = 15.0
EXPECTED_SEQUENCES = 333
EXPECTED_FRAME_PAIRS = 36_214
MAX_GATE_B_SAMPLES = 8
VALIDATION_PR = 184


@dataclass(frozen=True)
class ArchiveSpec:
    family: str
    relative_key: str
    sha256: str
    size: int
    intensity: str | None = None
    expected_sequences: int = 0
    expected_frame_pairs: int = 0


ARCHIVES = (
    ArchiveSpec(
        family="gopro",
        relative_key="GoPro/GOPRO_Large.zip",
        sha256="24532c036712515cf33803704421311c91f6a080e76049d7e5e7fd22389f128e",
        size=9_540_471_600,
        expected_sequences=33,
        expected_frame_pairs=3_214,
    ),
    ArchiveSpec(
        family="bsd",
        relative_key="BSD/BSD_1ms8ms.zip",
        sha256="a5858c926761be0d1fe4efbad5a12008c5d4980079cf368c7a38b1010b753775",
        size=9_234_635_471,
        intensity="1ms8ms",
        expected_sequences=100,
        expected_frame_pairs=11_000,
    ),
    ArchiveSpec(
        family="bsd",
        relative_key="BSD/BSD_2ms16ms.zip",
        sha256="07ba839224974de8a3fefd0ac9634ee742bc1450f9ee5b067c276741714cdb50",
        size=8_928_009_209,
        intensity="2ms16ms",
        expected_sequences=100,
        expected_frame_pairs=11_000,
    ),
    ArchiveSpec(
        family="bsd",
        relative_key="BSD/BSD_3ms24ms.zip",
        sha256="db14705307b4bcd75871c5efa832725a985dcdf398a63a737186ef0338a36ad2",
        size=8_573_144_786,
        intensity="3ms24ms",
        expected_sequences=100,
        expected_frame_pairs=11_000,
    ),
)


@dataclass(frozen=True)
class PipelineConfig:
    output_root: Path
    raw_root: Path | None = None
    range_read: bool = False
    range_cache_root: Path = Path(".range-cache")
    profile: str | None = None
    region: str = REGION
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    expected_sequences: int = EXPECTED_SEQUENCES
    expected_frame_pairs: int = EXPECTED_FRAME_PAIRS

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if self.sample_indices is not None:
            if not self.sample_indices or any(index < 0 for index in self.sample_indices):
                raise ValueError("sample_indices must contain non-negative zero-based indices")
            if len(set(self.sample_indices)) != len(self.sample_indices):
                raise ValueError("sample_indices must be unique")
            if max(self.sample_indices) >= self.expected_sequences:
                raise ValueError(
                    f"sample_indices must be below the frozen count {self.expected_sequences}"
                )
        if self.expected_sequences <= 0 or self.expected_frame_pairs <= 0:
            raise ValueError("expected inventory counts must be positive")
        if self.raw_root is None and not self.range_read:
            raise ValueError("use --raw-root for local ZIPs or --range-read for canonical S3 Raw")
