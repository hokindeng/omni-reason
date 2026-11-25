"""Public Task 309 pipeline API with lazy heavy-media imports."""

from .config import PipelineConfig

__all__ = ["PipelineConfig", "Task309Pipeline", "VidORSource"]


def __getattr__(name: str):
    if name == "Task309Pipeline":
        from .pipeline import Task309Pipeline

        return Task309Pipeline
    if name == "VidORSource":
        from .source import VidORSource

        return VidORSource
    raise AttributeError(name)
