"""Reuse the promoted Task 245 four-file sample writer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "_release_vendor" / "task245" / "core" / "sample.py"
_SPEC = importlib.util.spec_from_file_location("task245_sample_contract", _SOURCE)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load sample contract from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

TaskSample = _MODULE.TaskSample
validate_sample = _MODULE.validate_sample
write_sample = _MODULE.write_sample

__all__ = ["TaskSample", "validate_sample", "write_sample"]
