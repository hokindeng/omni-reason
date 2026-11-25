import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import CRF_LADDER  # noqa: E402
from src.pipeline.pipeline import crf_for  # noqa: E402
from src.pipeline.segmentation import plan_b  # noqa: E402
from src.pipeline.source import split_for  # noqa: E402


def test_crf_is_deterministic_and_bounded() -> None:
    assert crf_for("clip-a") == crf_for("clip-a")
    assert crf_for("clip-a") in CRF_LADDER


def test_split_is_stable() -> None:
    assert split_for("video-a") == split_for("video-a")
    assert split_for("video-a") in {"train", "validation", "test"}


def test_mode_b_boundaries() -> None:
    expected = {
        9: [],
        10: [(0, 10, False)],
        40: [(0, 40, False)],
        80: [(0, 80, False)],
        81: [(0, 81, False)],
        120: [(0, 120, True)],
        121: [(0, 121, True)],
        122: [(0, 81, False), (81, 122, False)],
        162: [(0, 81, False), (81, 162, False)],
        202: [(0, 81, False), (81, 202, True)],
        203: [(0, 81, False), (81, 162, False), (162, 203, False)],
        250: [(0, 81, False), (81, 162, False), (162, 250, True)],
    }
    for frames, ranges in expected.items():
        assert [
            (segment.start_frame, segment.end_frame, segment.tail_merged)
            for segment in plan_b(frames)
        ] == ranges


def test_mode_b_has_exact_coverage_without_overlap() -> None:
    for frames in range(10, 500):
        segments = plan_b(frames)
        assert segments[0].start_frame == 0
        assert segments[-1].end_frame == frames
        assert all(
            previous.end_frame == current.start_frame
            for previous, current in zip(segments, segments[1:])
        )
        assert sum(segment.num_frames for segment in segments) == frames
