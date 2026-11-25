from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config, media  # noqa: E402


def _decoded_frames(delta: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    frame = np.full((config.FRAME_SIZE, config.FRAME_SIZE, 3), delta, dtype=np.uint8)
    input_frames = [frame.copy() for _ in range(config.INPUT_FRAMES)]
    target_frames = [frame.copy() for _ in range(config.TARGET_FRAMES)]
    return input_frames, target_frames


def _rendered() -> dict[str, np.ndarray]:
    return {
        channel: np.zeros((config.FRAME_SIZE, config.FRAME_SIZE, 3), dtype=np.uint8)
        for channel in config.CHANNEL_ORDER
    }


def test_source_validation_accepts_normal_qp18_reconstruction_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_frames, target_frames = _decoded_frames(7)

    def fake_decode(path: Path):
        frames = input_frames if path.name.startswith("input") else target_frames
        return None, frames

    monkeypatch.setattr(media, "decode_video", fake_decode)
    metrics = media.validate_rendered_sources(
        Path("input.mp4"), Path("target.mp4"), _rendered()
    )
    assert config.MAX_DECODED_SOURCE_MAE == 8.0
    assert metrics["AGP"]["decoded_source_mae"] == 7.0
    assert metrics["RNA"]["input_decoded_source_mae"] == 7.0


def test_source_validation_rejects_error_above_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_frames, target_frames = _decoded_frames(9)

    def fake_decode(path: Path):
        frames = input_frames if path.name.startswith("input") else target_frames
        return None, frames

    monkeypatch.setattr(media, "decode_video", fake_decode)
    with pytest.raises(ValueError, match=r"MAE 9\.000000 > 8\.000000"):
        media.validate_rendered_sources(
            Path("input.mp4"), Path("target.mp4"), _rendered()
        )
