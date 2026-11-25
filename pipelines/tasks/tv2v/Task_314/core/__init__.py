"""Task-local entry point for the canonical repository Metadata 1.2 contract."""

from reference.metadata_contract.core.base import (  # noqa: F401
    compute_sample_fingerprint,
    validate_metadata,
    validate_metadata_set,
)

__all__ = (
    "compute_sample_fingerprint",
    "validate_metadata",
    "validate_metadata_set",
)
