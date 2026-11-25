from __future__ import annotations

import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import PROMPT  # noqa: E402
from src.pipeline.inventory import Candidate  # noqa: E402
from src.pipeline.pipeline import _video_filter  # noqa: E402


def candidate(orientation: str) -> Candidate:
    frames = tuple(Path(f"frame_{index}.jpg") for index in range(6))
    return Candidate(
        ordinal=0,
        source_id="0000",
        input_frames=frames,
        clean_gt=Path("clean.jpg"),
        window_start=0,
        variant_index=0,
        orientation=orientation,
        band_axis="vertical" if orientation == "clockwise_90" else "horizontal",
        source_record_sha256="0" * 64,
        input_sha256=tuple("1" * 64 for _ in frames),
        clean_gt_sha256="2" * 64,
    )


class PipelineTest(unittest.TestCase):
    def test_rotation_is_pair_safe_filter(self) -> None:
        native_filter = _video_filter(candidate("native"))
        rotated_filter = _video_filter(candidate("clockwise_90"))
        self.assertTrue(native_filter.startswith("fps=6,"))
        self.assertNotIn("transpose", native_filter)
        self.assertIn("transpose=clock", rotated_filter)

    def test_prompt_names_both_artifact_axes(self) -> None:
        self.assertIn("horizontal or vertical banding", PROMPT)
        self.assertIn("frame order", PROMPT)


if __name__ == "__main__":
    unittest.main()
