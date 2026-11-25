"""Load the repository-owned RV2V Metadata 1.0 implementation.

Keeping this adapter in ``core/`` makes the task use the exact reviewed
contract instead of carrying a stale private copy.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1] / "_release_vendor"
_CANONICAL = (
    _REPOSITORY_ROOT / "metadata_contract" / "core" / "base.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "task616_canonical_metadata_contract", _CANONICAL
)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover - installation error
    raise RuntimeError(f"cannot load canonical Metadata contract: {_CANONICAL}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

compute_sample_fingerprint = _MODULE.compute_sample_fingerprint
validate_metadata = _MODULE.validate_metadata
validate_sample_directory = _MODULE.validate_sample_directory

__all__ = [
    "compute_sample_fingerprint",
    "validate_metadata",
    "validate_sample_directory",
]
