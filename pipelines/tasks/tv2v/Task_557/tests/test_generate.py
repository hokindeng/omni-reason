from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
SPEC = importlib.util.spec_from_file_location("task557_generate", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_scale_publisher_bbox_clips_small_rounding_overflow() -> None:
    assert MODULE.scale_publisher_bbox([246.873, 173.921, 233.656, 86.167], (480, 360)) == (
        494,
        261,
        960,
        390,
    )


def test_scale_publisher_bbox_rejects_material_overflow() -> None:
    with pytest.raises(ValueError, match="exceeds the frame"):
        MODULE.scale_publisher_bbox([-3.0, 10.0, 100.0, 100.0], (480, 360))


def test_scale_publisher_bbox_rejects_empty_box() -> None:
    with pytest.raises(ValueError, match="positive width and height"):
        MODULE.scale_publisher_bbox([1.0, 2.0, 0.0, 4.0], (480, 360))
