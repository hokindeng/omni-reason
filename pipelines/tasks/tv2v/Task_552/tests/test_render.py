from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from src.pipeline.config import CONTENT_HEIGHT, HEIGHT, NUM_FRAMES, WIDTH  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    input_frame,
    answer_box,
    option_box,
    render_videos,
    target_frame,
)
from src.pipeline.selection import Place  # noqa: E402

OPTIONS = [
    Place("Seattle", "United States", 0, 0),
    Place("Vancouver", "Canada", 0, 0),
    Place("Portland", "United States", 0, 0),
    Place("Melbourne", "Australia", 0, 0),
]


class RenderContractTest(unittest.TestCase):
    def test_target_preserves_input_and_adds_only_green_outline(self) -> None:
        source = np.full((90, 160, 3), 127, dtype=np.uint8)
        rendered = input_frame(source, OPTIONS)
        target = target_frame(rendered, 2)
        self.assertEqual(target.shape, (HEIGHT, WIDTH, 3))
        x1, y1, x2, y2 = answer_box(2)
        allowed = np.zeros((HEIGHT, WIDTH), dtype=bool)
        allowed[y1 - 5 : y2 + 6, x1 - 5 : x2 + 6] = True
        self.assertTrue(np.array_equal(target[~allowed], rendered[~allowed]))
        blue, green, red = cv2.split(target)
        green_pixels = (
            (green > 200)
            & (green.astype(np.int16) - red.astype(np.int16) > 40)
            & (green.astype(np.int16) - blue.astype(np.int16) > 40)
        )
        self.assertGreater(np.count_nonzero(green_pixels), 1000)
        self.assertFalse(np.any(green_pixels & ~allowed))

    def test_input_has_four_english_city_country_cards(self) -> None:
        source = np.full((90, 160, 3), 127, dtype=np.uint8)
        rendered = input_frame(source, OPTIONS)
        self.assertEqual(rendered.shape, (HEIGHT, WIDTH, 3))
        for index in range(4):
            x1, y1, _, _ = option_box(index)
            self.assertGreater(int(rendered[y1:HEIGHT, x1 : x1 + 220].sum()), 0)
        self.assertEqual(tuple(rendered[CONTENT_HEIGHT, 0]), (49, 34, 20))

    def test_video_has_exactly_80_frames(self) -> None:
        frames = [
            np.full((90, 160, 3), index, dtype=np.uint8) for index in range(NUM_FRAMES)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sample"
            render_videos(frames, OPTIONS, 1, output)
            for role in ("input", "target"):
                capture = cv2.VideoCapture(str(output / f"{role}_video.mp4"))
                try:
                    self.assertTrue(capture.isOpened())
                    self.assertEqual(
                        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), NUM_FRAMES
                    )
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), WIDTH)
                    self.assertEqual(
                        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), HEIGHT
                    )
                    self.assertAlmostEqual(
                        capture.get(cv2.CAP_PROP_FPS), 10.0, places=2
                    )
                finally:
                    capture.release()

    def test_renderer_rejects_79_frames(self) -> None:
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        with (
            tempfile.TemporaryDirectory() as temporary,
            self.assertRaisesRegex(ValueError, "exactly 80"),
        ):
            render_videos([frame] * 79, OPTIONS, 0, Path(temporary) / "sample")


if __name__ == "__main__":
    unittest.main()
