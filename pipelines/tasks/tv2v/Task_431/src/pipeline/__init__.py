"""Task 431 source authority, planning, and Gate B render helpers."""

from .generation import (
    FrameGaze,
    GazeObservation,
    aggregate_gaze_window,
    decode_source_video_window,
    generate_from_trusted_sources,
    generate_from_trusted_sources_synthetic,
    parse_begaze_text,
    prepare_labels_for_candidate,
    render_gaze_target,
    validate_sample_directory,
    write_sample,
)
from .source import build_source_census, load_video_inventory
from .task_contract import load_trusted_generation_candidates, plan_generation

__all__ = [
    "FrameGaze",
    "GazeObservation",
    "aggregate_gaze_window",
    "build_source_census",
    "decode_source_video_window",
    "generate_from_trusted_sources",
    "generate_from_trusted_sources_synthetic",
    "load_video_inventory",
    "load_trusted_generation_candidates",
    "plan_generation",
    "parse_begaze_text",
    "prepare_labels_for_candidate",
    "render_gaze_target",
    "validate_sample_directory",
    "write_sample",
]
