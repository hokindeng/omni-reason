"""TartanAir metric-depth heatmap overlay pipeline."""

from .config import TASK_ID, TASK_NAME, load_config
from .media import depth_heatmap, overlay_depth
from .source import Candidate, discover_candidates

__all__ = [
    "TASK_ID",
    "TASK_NAME",
    "Candidate",
    "depth_heatmap",
    "discover_candidates",
    "load_config",
    "overlay_depth",
]
