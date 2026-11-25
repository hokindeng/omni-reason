from dataclasses import dataclass

TASK_ID = "Task_540"
TASK_NAME = "composite_video_dot_crawl_removal"
PIPELINE_NAME = "Task_540_composite_video_dot_crawl_removal_data-pipeline"
PIPELINE_VERSION = "0.1.0"
FPS = 29.97
WIDTH = 640
HEIGHT = 360


@dataclass(frozen=True)
class CompositeProfile:
    """Normalized composite-video parameters used by the deterministic model."""

    standard: str = "NTSC"
    chroma_frequency: float = 0.25
    line_phase: float = 0.5
    frame_phase: float = 0.25
    luma_bandwidth: float = 0.18
    chroma_bandwidth: float = 0.09
    separation_leak: float = 0.30

    @classmethod
    def for_standard(cls, standard: str) -> "CompositeProfile":
        value = standard.upper()
        if value == "NTSC":
            return cls("NTSC", 0.25, 0.5, 0.25, 0.08, 0.04, 1.20)
        if value == "PAL":
            return cls("PAL", 0.20, 0.5, 0.5, 0.07, 0.035, 1.20)
        raise ValueError("standard must be NTSC or PAL")
