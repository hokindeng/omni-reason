"""Deterministic shot-transition annotation generator."""

from .config import TASK_ID, TASK_NAME, candidate_config


def generate_candidate(*args, **kwargs):
    """Import the heavy rendering stack only when generation is requested."""
    from .generator import generate_candidate as implementation

    return implementation(*args, **kwargs)

__all__ = ["TASK_ID", "TASK_NAME", "candidate_config", "generate_candidate"]
