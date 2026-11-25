from pathlib import Path

import pytest

from src.pipeline.source import inventory_stsvd


def test_requires_stsvd_directories(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="img_dir"):
        inventory_stsvd(tmp_path)


def test_smoke_clean_key_mismatch_fails(tmp_path: Path) -> None:
    (tmp_path / "img_dir").mkdir()
    (tmp_path / "clean_dir").mkdir()
    (tmp_path / "img_dir" / "with_smoke1.mp4").touch()
    (tmp_path / "clean_dir" / "without_smoke2.mp4").touch()
    with pytest.raises(ValueError, match="mismatch"):
        inventory_stsvd(tmp_path)
