"""Load the promoted repository Metadata 1.2 validator."""

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "_release_vendor" / "task245" / "core" / "base.py"
_SPEC = importlib.util.spec_from_file_location("task245_metadata_contract", _SOURCE)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load metadata contract from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

compute_sample_fingerprint = _MODULE.compute_sample_fingerprint
validate_metadata = _MODULE.validate_metadata
validate_metadata_set = _MODULE.validate_metadata_set

__all__ = ["compute_sample_fingerprint", "validate_metadata", "validate_metadata_set"]
