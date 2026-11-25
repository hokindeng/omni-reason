from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.pipeline import render
from src.pipeline.signals import OverflowSeries


class RenderTest(unittest.TestCase):
    def test_input_is_unchanged_and_target_changes_only_bottom_panel(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.avi"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (640, 480)
            )
            self.assertTrue(writer.isOpened())
            for value in (70, 150):
                frame = np.full((480, 640, 3), value, dtype=np.uint8)
                cv2.rectangle(frame, (180, 80), (460, 300), (20, 210, 90), -1)
                writer.write(frame)
            writer.release()

            capture = cv2.VideoCapture(str(source))
            decoded = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                decoded.append(frame.copy())
            capture.release()
            self.assertEqual(len(decoded), 2)

            state = OverflowSeries(
                received_fraction=np.array([0.0, 1.1]),
                status=("SAFE", "OVERFLOW"),
                initial_mass_g=200.0,
                final_mass_g=100.0,
                transferred_ml=100.0,
                receiver_capacity_ml=90.0,
            )
            outputs: dict[str, list[np.ndarray]] = {}

            class CapturingWriter:
                def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
                    self.frames = outputs.setdefault(path.name, [])

                def write(self, frame: np.ndarray) -> None:
                    self.frames.append(frame.copy())

                def close(self) -> None:
                    pass

            with patch.object(render, "_Writer", CapturingWriter):
                summary = render.render_pair(
                    source,
                    Path(root) / "input_video.mp4",
                    Path(root) / "target_video.mp4",
                    state,
                )

            self.assertEqual(summary.frames, 2)
            for index, source_frame in enumerate(decoded):
                self.assertTrue(
                    np.array_equal(outputs["input_video.mp4"][index], source_frame)
                )
                self.assertTrue(
                    np.array_equal(
                        outputs["target_video.mp4"][index][:-78], source_frame[:-78]
                    )
                )
            self.assertFalse(
                np.array_equal(
                    outputs["target_video.mp4"][0][-78:],
                    outputs["target_video.mp4"][1][-78:],
                )
            )

            with patch.object(render, "_Writer", CapturingWriter):
                reference_summary = render.render_reference(
                    source,
                    Path(root) / "overflow_status_example.mp4",
                )
            self.assertEqual(reference_summary.frames, 2)
            self.assertTrue(
                np.array_equal(
                    outputs["overflow_status_example.mp4"][0][:-78],
                    decoded[0][:-78],
                )
            )
            self.assertFalse(
                np.array_equal(
                    outputs["overflow_status_example.mp4"][0][-78:],
                    decoded[0][-78:],
                )
            )
            self.assertTrue(
                np.array_equal(
                    outputs["overflow_status_example.mp4"][0][-78:],
                    outputs["overflow_status_example.mp4"][1][-78:],
                )
            )
            self.assertFalse(
                np.array_equal(
                    outputs["overflow_status_example.mp4"][0][-78:],
                    outputs["target_video.mp4"][0][-78:],
                )
            )


if __name__ == "__main__":
    unittest.main()
