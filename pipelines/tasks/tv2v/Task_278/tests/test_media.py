from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from src.pipeline import config, media

_INFO = media.MediaInfo(
    width=config.WIDTH,
    height=config.HEIGHT,
    fps=Fraction(config.FPS, 1),
    frames=config.WINDOW_FRAMES,
    codec="h264",
    pixel_format=config.OUTPUT_PIXEL_FORMAT,
)


def test_pair_retries_both_roles_at_one_common_qp(tmp_path: Path) -> None:
    input_path = tmp_path / "input_video.mp4"
    target_path = tmp_path / "target_video.mp4"
    calls: list[tuple[str, str]] = []

    def fake_encode(
        path: Path,
        _frames: object,
        *,
        intra_frames: object,
        qp: str,
        enforce_size: bool,
    ) -> media.MediaInfo:
        del intra_frames
        assert enforce_size is False
        calls.append((path.name, qp))
        size = {
            ("input_video.mp4", "30"): config.OUTPUT_MAX_BYTES + 1,
            ("target_video.mp4", "30"): config.OUTPUT_MAX_BYTES // 2,
            ("input_video.mp4", "31"): config.OUTPUT_MAX_BYTES - 1,
            ("target_video.mp4", "31"): config.OUTPUT_MAX_BYTES // 2,
        }[(path.name, qp)]
        with path.open("wb") as handle:
            handle.truncate(size)
        return _INFO

    with (
        patch.object(config, "OUTPUT_QP_CANDIDATES", ("30", "31")),
        patch.object(media, "encode_video", side_effect=fake_encode),
    ):
        result = media.encode_video_pair(
            input_path,
            [object()] * config.WINDOW_FRAMES,
            input_intra_frames=(1, 2),
            target_path=target_path,
            target_frames=[object()] * config.WINDOW_FRAMES,
            target_intra_frames=(1, 2),
        )

    assert result == media.EncodedVideoPair(_INFO, _INFO, "31")
    assert calls == [
        ("input_video.mp4", "30"),
        ("target_video.mp4", "30"),
        ("input_video.mp4", "31"),
        ("target_video.mp4", "31"),
    ]
    assert input_path.stat().st_size == config.OUTPUT_MAX_BYTES - 1
    assert target_path.stat().st_size == config.OUTPUT_MAX_BYTES // 2


def test_pair_reports_structured_exclusion_after_qp34(tmp_path: Path) -> None:
    assert config.OUTPUT_QP_CANDIDATES == ("30", "31", "32", "33", "34")
    input_path = tmp_path / "input_video.mp4"
    target_path = tmp_path / "target_video.mp4"

    def fake_encode(
        path: Path,
        _frames: object,
        *,
        intra_frames: object,
        qp: str,
        enforce_size: bool,
    ) -> media.MediaInfo:
        del intra_frames
        assert qp == "34"
        assert enforce_size is False
        size = config.OUTPUT_MAX_BYTES + (1 if path == input_path else 2)
        with path.open("wb") as handle:
            handle.truncate(size)
        return _INFO

    with (
        patch.object(config, "OUTPUT_QP_CANDIDATES", ("34",)),
        patch.object(media, "encode_video", side_effect=fake_encode),
        pytest.raises(media.SizeCeilingExceededError) as caught,
    ):
        media.encode_video_pair(
            input_path,
            [object()] * config.WINDOW_FRAMES,
            input_intra_frames=(1, 2),
            target_path=target_path,
            target_frames=[object()] * config.WINDOW_FRAMES,
            target_intra_frames=(1, 2),
        )

    assert caught.value.exclusion_record() == {
        "reason": "encoded-pair-exceeds-size-ceiling",
        "allowed_common_qps": ["34"],
        "input_video_bytes_at_final_qp": config.OUTPUT_MAX_BYTES + 1,
        "target_video_bytes_at_final_qp": config.OUTPUT_MAX_BYTES + 2,
        "per_video_size_ceiling_bytes": config.OUTPUT_MAX_BYTES,
    }
