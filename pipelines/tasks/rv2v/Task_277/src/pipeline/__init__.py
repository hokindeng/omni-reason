"""Deterministic DSEC+M3ED Event-guided RGB continuation producer."""

from .inventory import load_multisource_bundle
from .pipeline import generate, validate_task_sample

__all__ = ["generate", "load_multisource_bundle", "validate_task_sample"]
