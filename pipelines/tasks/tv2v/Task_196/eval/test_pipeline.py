from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import TaskPipeline


def test_center_crop_is_square_and_deterministic() -> None:
    frame = np.arange(720 * 1280 * 3, dtype=np.uint8).reshape(720, 1280, 3)
    first = TaskPipeline._center_crop(frame)
    second = TaskPipeline._center_crop(frame)
    assert first.shape == (512, 512, 3)
    assert np.array_equal(first, second)


def test_inventory_order_and_variants(tmp_path: Path) -> None:
    sequence = tmp_path / "val" / "Type1" / "example"
    sequence.mkdir(parents=True)
    for index in range(34):
        (sequence / f"{index:04d}.png").touch()
    candidates = TaskPipeline(tmp_path, tmp_path / "out", "0" * 40).inventory()
    assert len(candidates) == 3
    assert [(item.frame_start, item.field_order, item.temporal_gap) for item in candidates[:3]] == [
        (0, "top_field_first", 1),
        (0, "bottom_field_first", 1),
        (0, "top_field_first", 2),
    ]
