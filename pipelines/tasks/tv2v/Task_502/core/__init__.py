"""Shared Metadata 1.2 and four-file helpers."""

from .base import (
    assert_clean_worktree,
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
    validate_metadata_set,
    write_json_create_only,
)
from .sample import (
    TaskSample,
    inspect_video,
    sha256_file,
    validate_sample,
    write_sample,
)

__all__ = [
    "TaskSample",
    "assert_clean_worktree",
    "compute_sample_fingerprint",
    "inspect_video",
    "resolve_clean_commit",
    "sha256_file",
    "validate_metadata",
    "validate_metadata_set",
    "validate_sample",
    "write_json_create_only",
    "write_sample",
]
