"""Frozen Task_440 identity, media, and candidate census."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_440"
TASK_NAME = "deformable_object_strain_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.1"
PROMPT = (
    "Visualize the deformable object's strain over time: overlay a strain-magnitude "
    "heatmap on the deformed region, trace the deformed boundary, and show the applied "
    "force direction while preserving the original motion, framing, and timing."
)
WIDTH = 320
HEIGHT = 320
FPS = 12
NUM_FRAMES = 48
GRID_ROWS = 11
GRID_COLUMNS = 15
EXPECTED_FULL_SAMPLES = 4096
SEED_BASE = 440_000_000
CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
MATERIALS = ("cloth", "sponge", "rubber", "thin_plate")
LOAD_TYPES = ("tension", "compression", "shear", "indentation")
INTENSITIES = ("low", "medium", "high")
GATE_B_INDICES = (0, 5, 10, 15, 17, 22, 43, 44)
LOCAL_OUTPUT_ROOT = Path("outputs/task440")


@dataclass(frozen=True)
class Candidate:
    index: int
    candidate_id: str
    seed: int
    material: str
    load_type: str
    intensity: str
    intensity_value: float
    stiffness_scale: float
    poisson_ratio: float
    indenter_x: float
    background_variant: int

    def optional(self) -> dict[str, object]:
        return {
            "candidate_index": self.index,
            "seed": self.seed,
            "material": self.material,
            "load_type": self.load_type,
            "intensity": self.intensity,
            "intensity_value": self.intensity_value,
            "stiffness_scale": self.stiffness_scale,
            "poisson_ratio": self.poisson_ratio,
            "indenter_x": self.indenter_x,
            "background_variant": self.background_variant,
        }


def candidate(index: int) -> Candidate:
    if not 0 <= index < EXPECTED_FULL_SAMPLES:
        raise ValueError(f"candidate index must be in 0..{EXPECTED_FULL_SAMPLES - 1}")
    material = MATERIALS[index % len(MATERIALS)]
    load_type = LOAD_TYPES[(index // len(MATERIALS)) % len(LOAD_TYPES)]
    intensity = INTENSITIES[(index // 16) % len(INTENSITIES)]
    base = {"low": 0.13, "medium": 0.20, "high": 0.28}[intensity]
    stiffness = {"cloth": 1.15, "sponge": 1.0, "rubber": 0.78, "thin_plate": 0.52}[
        material
    ]
    poisson = {"cloth": 0.34, "sponge": 0.22, "rubber": 0.46, "thin_plate": 0.29}[
        material
    ]
    variant = index // 48
    indenter_x = (-0.45, 0.0, 0.45)[variant % 3]
    return Candidate(
        index=index,
        candidate_id=f"candidate-{index:06d}",
        seed=SEED_BASE + index,
        material=material,
        load_type=load_type,
        intensity=intensity,
        intensity_value=base,
        stiffness_scale=stiffness,
        poisson_ratio=poisson,
        indenter_x=indenter_x,
        background_variant=(variant // 3) % 4,
    )


def sample_id(index: int) -> str:
    candidate(index)
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"
