"""Task_534 pipeline API."""

from .acquire import acquire_manifest
from .pipeline import generate_sample

__all__ = ["acquire_manifest", "generate_sample"]
