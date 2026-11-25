"""Task-local entry point to the normative repository Metadata 1.0 validator."""

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import (  # noqa: F401
    compute_sample_fingerprint,
    validate_canonical_sample_id,
    validate_metadata,
    validate_metadata_set,
    validate_sample_directory,
)

__all__ = [
    "compute_sample_fingerprint",
    "validate_canonical_sample_id",
    "validate_metadata",
    "validate_metadata_set",
    "validate_sample_directory",
]
