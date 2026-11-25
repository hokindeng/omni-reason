"""Task 322 physical-point tracking pipeline."""

from typing import Any


__all__ = ["generate", "validate_sample", "write_sample"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from .pipeline import generate, validate_sample, write_sample

    return {
        "generate": generate,
        "validate_sample": validate_sample,
        "write_sample": write_sample,
    }[name]
