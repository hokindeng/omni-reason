"""EPIC-KITCHENS-100 action-prediction overlay pipeline."""

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate

__all__ = ["DEFAULT_CONFIG", "Candidate", "PipelineConfig"]
