"""Task_331 robot tool/target semantic-role highlighting pipeline."""

from typing import Any

__all__ = ["generate"]


def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Import heavy media dependencies only when generation is requested."""

    from .pipeline import generate as implementation

    return implementation(*args, **kwargs)
