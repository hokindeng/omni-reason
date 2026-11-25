"""Task 279 deterministic multiview continuation primitives."""

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import CANDIDATES, Candidate
from .selection import select_candidates
from .source import SourceAudit, audit_source, state_at_boundary

__all__ = [
    "DEFAULT_CONFIG",
    "CANDIDATES",
    "Candidate",
    "PipelineConfig",
    "SourceAudit",
    "audit_source",
    "select_candidates",
    "state_at_boundary",
]
