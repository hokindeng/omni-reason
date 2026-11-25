from __future__ import annotations

import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import OUTPUT_SIZE, PIPELINE_VERSION, SOURCE_SIZE  # noqa: E402
from src.pipeline.pipeline import _decoded_frame_std_min  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    UnusableWindowError,
    render_window,
    write_video_pair,
)
from src.pipeline.sources import RawFrame  # noqa: E402


def _stream(path: Path) -> dict:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        return next(reader)
    finally:
        reader.close()


def test_version_is_full_audit_repair() -> None:
    assert PIPELINE_VERSION == "0.3.0"


def test_render_window_rejects_blank_diffuse_frame() -> None:
    width, height = SOURCE_SIZE
    frame = RawFrame(
        color=np.ones((height, width, 3), dtype=np.float32),
        diffuse_reflectance=np.zeros((height, width, 3), dtype=np.float32),
        render_entity_id=np.zeros((height, width), dtype=np.int32),
    )
    with pytest.raises(
        UnusableWindowError, match="blank diffuse-reflectance frame"
    ):
        render_window([frame])


def test_video_pair_uses_yuv444p_and_detects_decoded_blank(tmp_path: Path) -> None:
    width, height = OUTPUT_SIZE
    x = np.arange(width, dtype=np.uint16)[None, :]
    y = np.arange(height, dtype=np.uint16)[:, None]
    textured = np.stack(
        (
            np.broadcast_to(x % 256, (height, width)),
            np.broadcast_to(y % 256, (height, width)),
            (x + y) % 256,
        ),
        axis=2,
    ).astype(np.uint8)
    blank = np.zeros_like(textured)
    input_path = tmp_path / "input_video.mp4"
    target_path = tmp_path / "target_video.mp4"

    assert write_video_pair(
        [textured, textured], [blank, textured], input_path, target_path
    ) == 2
    assert str(_stream(input_path)["pix_fmt"]).startswith("yuv444p")
    assert str(_stream(target_path)["pix_fmt"]).startswith("yuv444p")
    assert _decoded_frame_std_min(target_path) < 0.5
