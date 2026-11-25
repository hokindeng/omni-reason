from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


CADENCE_PATH = Path(__file__).resolve().parents[1] / "src/pipeline/cadence.py"
SPEC = importlib.util.spec_from_file_location("task279_cadence", CADENCE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load Task279 cadence module")
CADENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CADENCE)
ORDERED_VIEWS = CADENCE.ORDERED_VIEWS
SourceCadenceError = CADENCE.SourceCadenceError
audit_native_source_cadence = CADENCE.audit_native_source_cadence


class NativeCadenceTest(unittest.TestCase):
    @staticmethod
    def handle(right: list[bytes]) -> dict[str, list[bytes]]:
        changing = [f"frame-{index}".encode() for index in range(len(right))]
        return {
            f"camera_observations/color_images/{view}": (
                right if view == "camera_right" else changing
            )
            for view in ORDERED_VIEWS
        }

    def test_all_views_with_native_holds_pass(self) -> None:
        frames = [f"frame-{index // 2}".encode() for index in range(30)]
        result = audit_native_source_cadence(
            self.handle(frames),
            tuple(range(30)),
            source_fps=60.0,
            window="target",
        )
        self.assertEqual(14, result["camera_right"]["payload_change_count"])

    def test_long_single_view_freeze_is_a_structured_exclusion(self) -> None:
        right = [b"moving-0", b"moving-1"] + [b"frozen"] * 28
        with self.assertRaises(SourceCadenceError) as raised:
            audit_native_source_cadence(
                self.handle(right),
                tuple(range(30)),
                source_fps=60.0,
                window="target",
            )
        self.assertEqual("target", raised.exception.finding["window"])
        self.assertEqual("camera_right", raised.exception.finding["view"])
        self.assertEqual(28, raised.exception.finding["maximum_identical_run_frames"])


if __name__ == "__main__":
    unittest.main()
