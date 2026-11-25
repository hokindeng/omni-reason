"""Task-local copy of the canonical TV2V Metadata 1.2 core."""

from .base import (
    assert_clean_worktree,
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
    validate_metadata_set,
)

__all__ = [
    "assert_clean_worktree",
    "compute_sample_fingerprint",
    "resolve_clean_commit",
    "validate_metadata",
    "validate_metadata_set",
]
