"""Shared Metadata 1.2 and four-file helpers."""

from .base import (
    METADATA_SCHEMA_CURRENT,
    METADATA_SCHEMA_LEGACY,
    assert_clean_worktree,
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
    validate_metadata_set,
)
from .sample import (
    TaskSample,
    inspect_video,
    publish_sample,
    sha256_file,
    validate_sample,
    write_sample,
)

__all__ = [
    "METADATA_SCHEMA_CURRENT",
    "METADATA_SCHEMA_LEGACY",
    "TaskSample",
    "assert_clean_worktree",
    "compute_sample_fingerprint",
    "inspect_video",
    "publish_sample",
    "resolve_clean_commit",
    "sha256_file",
    "validate_metadata",
    "validate_metadata_set",
    "validate_sample",
    "write_sample",
]
