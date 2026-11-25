from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_439"
TASK_NAME = "reference_guided_liquid_pouring_overflow_status_visualization"
PIPELINE_VERSION = "1.1.0"
SOURCE_DATASET = "USF RPAL Daily Interactive Manipulation - Pouring Data"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_439_liquid_pouring_state_visualization_data-pipeline/"
)
WATER_ARCHIVE_BYTES = 785_251_751
WATER_ARCHIVE_SHA256 = "daa0b960e071956910592ca7f3cb8e09f0b33a4540043a579aaa54db19bfb44b"
EXPECTED_WATER_TRIALS = 596
EXPECTED_ELIGIBLE_WATER_TRIALS = 594
MAX_SENSOR_EDGE_HOLD_MS = 250.0
FPS = 30.0

CUP_DIMENSIONS_MM = {
    1: (54, 28), 2: (63, 28), 3: (69, 34),
    4: (84, 44), 5: (79, 99), 6: (81, 93),
}
CONTAINER_DIMENSIONS_MM = {
    1: (163, 52), 2: (80, 94), 3: (95, 120),
    4: (81, 93), 5: (79, 99), 6: (92, 108),
    7: (133, 235), 8: (266, 67), 9: (78, 136), 10: (91, 123),
}

PROMPT = """Use the supplied Reference video only as a fixed visual legend for the panel layout, colors, and ordered labels. Its panel always shows all four categories and never indicates or changes an active status; it does not provide the answer or a capacity progression. Transform the Input water-pouring video into a frame-aligned overflow-status visualization while preserving every Input frame, timing, camera view, and scene detail. Add a compact bottom panel labeled SENSOR-ESTIMATED OVERFLOW STATUS. In the Target, at every frame, show all four ordered levels and clearly highlight exactly one active receiver-fill level: SAFE below 70% estimated capacity, WATCH from 70% to below 85%, NEAR FULL from 85% to below 100%, or OVERFLOW at or above 100%. Infer the Input's status independently from the Input; do not copy the Reference action, timing, identity, or any apparent liquid state. Do not display milliliters, numeric capacity, flow speed, tracker direction, or a motion heatmap. Treat OVERFLOW as estimated capacity exceedance rather than proof of a visibly observed spill. Keep the physical action visible: do not add blur, pixelation, black boxes, or other masking. Do not invent splashes, alter the action, remove frames, or expose audio or subject identifiers."""


@dataclass(frozen=True)
class PipelineConfig:
    raw_dir: Path
    output_dir: Path
    pipeline_commit: str
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            if not self.candidate_indices or any(i <= 0 for i in self.candidate_indices):
                raise ValueError("candidate_indices must contain positive one-based indices")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")
