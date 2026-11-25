"""Frozen Task_353 behavior and identity constants."""

from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_353"
TASK_NAME = "domino_chain_trigger_order_reconstruction"
PIPELINE_VERSION = "0.1.0"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_353_domino_chain_trigger_order_reconstruction_data-pipeline"
)
PROMPT = (
    "Number the participating chain objects in their true trigger order. "
    "Keep each number visible after triggering, briefly highlight the object when it is "
    "triggered, leave objects that never trigger unnumbered, and give objects first triggered "
    "in the same frame the same rank."
)
SPLIT_ORDER = ("dynamics", "readout", "test")
SPLIT_OFFSETS = {"dynamics": 0, "readout": 2000, "test": 2996}


@dataclass(frozen=True)
class RenderConfig:
    tilt_threshold_degrees: float = 10.0
    angular_speed_threshold_rad_s: float = 0.5
    persistence_frames: int = 2
    highlight_frames: int = 5
    highlight_alpha: float = 0.45
    fps: float = 30.0
