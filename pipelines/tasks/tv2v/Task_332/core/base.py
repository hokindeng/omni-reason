"""Re-export the canonical repository Metadata 1.2 implementation."""

from reference.metadata_contract.core.base import (  # noqa: F401
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
    validate_metadata_set,
)
