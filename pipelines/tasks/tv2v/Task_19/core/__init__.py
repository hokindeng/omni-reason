"""Task 19 helpers built on the repository Metadata Contract 1.2 reference."""

from .base import (
    METADATA_SCHEMA_CURRENT,
    METADATA_SCHEMA_LEGACY,
    TaskSample,
    ValidationError,
    assert_clean_worktree,
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
    validate_metadata_set,
    validate_sample,
    write_sample,
)

__all__ = [
    "METADATA_SCHEMA_CURRENT",
    "METADATA_SCHEMA_LEGACY",
    "TaskSample",
    "ValidationError",
    "assert_clean_worktree",
    "compute_sample_fingerprint",
    "resolve_clean_commit",
    "validate_metadata",
    "validate_metadata_set",
    "validate_sample",
    "write_sample",
]
