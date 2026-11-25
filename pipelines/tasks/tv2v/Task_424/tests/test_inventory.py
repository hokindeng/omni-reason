from __future__ import annotations

import importlib
import sys
from pathlib import Path

from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = TASK_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))
MODULE = importlib.import_module("pipeline.inventory")


def _write_pair(
    root: Path,
    split: str,
    sequence: str,
    snowy_frames: int = 3,
    clean_frames: int | None = None,
) -> None:
    clean_frames = snowy_frames if clean_frames is None else clean_frames
    for role, count, offset in (
        ("snow", snowy_frames, 0),
        ("clean", clean_frames, 80),
    ):
        directory = root / split / role / sequence
        directory.mkdir(parents=True)
        for index in range(count):
            image = Image.new("RGB", (8, 6), color=(index + offset, 3, 7))
            image.save(directory / f"{index:04d}.jpg")


def test_inventory_orders_all_splits_and_preserves_complete_pairs(tmp_path: Path) -> None:
    _write_pair(tmp_path, "train", "00010")
    _write_pair(tmp_path, "train", "00002", snowy_frames=2)
    _write_pair(tmp_path, "test", "00001", snowy_frames=4)
    result, candidates = MODULE.inventory(tmp_path)
    assert result["candidate_count"] == 3
    assert result["excluded_count"] == 0
    assert result["frame_pair_count"] == 9
    assert [row.source_id for row in candidates] == [
        "train/00002",
        "train/00010",
        "test/00001",
    ]
    assert [row.ordinal for row in candidates] == [0, 1, 2]
    assert all(row.fps == 30 for row in candidates)


def test_inventory_excludes_mismatched_pair_without_truncation(tmp_path: Path) -> None:
    _write_pair(tmp_path, "train", "00000", snowy_frames=4, clean_frames=3)
    _write_pair(tmp_path, "train", "00001", snowy_frames=2)
    result, candidates = MODULE.inventory(tmp_path)
    assert [row.source_id for row in candidates] == ["train/00001"]
    assert result["excluded_count"] == 1
    exclusion = result["exclusions"][0]
    assert exclusion["sequence_id"] == "00000"
    assert exclusion["reason"] == "frame-name-set-mismatch"
    assert (exclusion["snowy_frame_count"], exclusion["clean_frame_count"]) == (4, 3)


def test_full_selection_forbids_caps_and_validation_is_first_n() -> None:
    assert MODULE.select_candidate_ordinals(5, "validation", None, 3) == [0, 1, 2]
    try:
        MODULE.select_candidate_ordinals(5, "full", None, 3)
    except ValueError as error:
        assert "forbids sample caps" in str(error)
    else:
        raise AssertionError("Full must not accept a sample cap")


def test_inventory_rejects_missing_role_directory(tmp_path: Path) -> None:
    (tmp_path / "train" / "snow" / "00001").mkdir(parents=True)
    try:
        MODULE.inventory(tmp_path)
    except ValueError as error:
        assert "missing snow/clean role directory" in str(error)
    else:
        raise AssertionError("missing clean role directory must fail closed")
