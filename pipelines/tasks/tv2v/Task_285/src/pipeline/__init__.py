from .config import PipelineConfig

__all__ = ["PipelineConfig", "TaskPipeline"]


def __getattr__(name: str):
    if name == "TaskPipeline":
        from .pipeline import TaskPipeline

        return TaskPipeline
    raise AttributeError(name)
