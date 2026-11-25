"""Deterministic Kubric point-trajectory generator."""

from typing import Any

__all__ = ["generate_dataset"]


def __getattr__(name: str) -> Any:
    if name != "generate_dataset":
        raise AttributeError(name)
    from .generator import generate_dataset

    return generate_dataset
