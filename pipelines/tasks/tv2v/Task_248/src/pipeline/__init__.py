"""Task 248 deterministic TAO pipeline."""

from .config import PipelineConfig
from .source import TAOSource

__all__ = ["PipelineConfig", "TAOSource", "Task248Pipeline"]


def __getattr__(name: str):
    if name == "Task248Pipeline":
        from .pipeline import Task248Pipeline

        return Task248Pipeline
    raise AttributeError(name)
