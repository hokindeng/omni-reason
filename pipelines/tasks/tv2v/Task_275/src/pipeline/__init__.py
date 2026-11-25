"""Recorded OakInk2 future-RGB continuation construction for Task 275."""

__all__ = ["TaskPipeline"]


def __getattr__(name: str):
    if name == "TaskPipeline":
        from .pipeline import TaskPipeline

        return TaskPipeline
    raise AttributeError(name)
