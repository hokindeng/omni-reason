from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import background_contrast


def rgba_square(gray: int) -> np.ndarray:
    image = np.zeros((128, 128, 4), dtype=np.uint8)
    image[16:112, 16:112, :3] = gray
    image[16:112, 16:112, 3] = 255
    return image


class BackgroundContrastTests(unittest.TestCase):
    def test_frozen_repair_set_identity(self) -> None:
        background_contrast.validate_policy_contract()
        self.assertEqual(len(background_contrast.BASE_REPAIR_ORDINALS), 135)
        self.assertEqual(len(background_contrast.INTERIOR_REPAIR_ORDINALS), 52)
        self.assertFalse(
            background_contrast.BASE_REPAIR_ORDINALS
            & background_contrast.INTERIOR_REPAIR_ORDINALS
        )
        self.assertEqual(len(background_contrast.REPAIR_ORDINALS), 187)
        self.assertEqual(
            background_contrast.repair_id_list_sha256(),
            background_contrast.REPAIR_ID_LIST_SHA256,
        )
        self.assertTrue(
            background_contrast.is_repair_sample(
                "Task_13_novel_view_generation_000008798"
            )
        )
        self.assertTrue(
            background_contrast.is_repair_sample(
                "Task_13_novel_view_generation_000008061"
            )
        )
        self.assertFalse(
            background_contrast.is_repair_sample(
                "Task_13_novel_view_generation_000008799"
            )
        )

    def test_composite_preserves_opaque_foreground_rgb(self) -> None:
        rgba = rgba_square(217)
        for gray in (*background_contrast.PALETTE_GRAY_SRGB, 255):
            composited = background_contrast.composite_rgba(rgba, gray)
            self.assertTrue(np.all(composited[20:108, 20:108] == 217))
            self.assertTrue(np.all(composited[0, 0] == gray))

    def test_foreground_digest_binds_pixels_not_png_container(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.png", root / "second.png"
            image = rgba_square(217)
            self.assertTrue(cv2.imwrite(str(first), image, [cv2.IMWRITE_PNG_COMPRESSION, 0]))
            self.assertTrue(cv2.imwrite(str(second), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]))
            self.assertNotEqual(
                hashlib.sha256(first.read_bytes()).hexdigest(),
                hashlib.sha256(second.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                background_contrast.foreground_sha256({"frame": first}),
                background_contrast.foreground_sha256({"frame": second}),
            )

    def _run_selection(self, values: list[int], destination: Path) -> dict:
        foreground_paths = {}
        views = []
        for index, value in enumerate(values):
            name = f"frame_{index:04d}"
            path = destination / f"{name}.png"
            self.assertTrue(cv2.imwrite(str(path), rgba_square(value)))
            foreground_paths[name] = path
            views.append({
                "role": "input" if index % 2 == 0 else "target",
                "frame_index": index,
                "frame": name,
                "azimuth_degrees": float(index * 10),
            })
        return background_contrast.select_and_composite(
            foreground_paths,
            views,
            destination / "composited",
        )

    def test_lightest_passing_palette_outcomes(self) -> None:
        cases = (
            ([0], 208),
            ([208], 128),
            ([208, 128], 48),
        )
        for values, expected in cases:
            with self.subTest(values=values), tempfile.TemporaryDirectory() as temporary:
                result = self._run_selection(values, Path(temporary))
                self.assertEqual(
                    result["selected_background_rgb_srgb"],
                    [expected, expected, expected],
                )
                for output in (Path(temporary) / "composited").glob("*.png"):
                    image = cv2.imread(str(output), cv2.IMREAD_COLOR)
                    self.assertTrue(np.all(image[0, 0] == expected))

    def test_fail_closed_when_no_palette_value_passes(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            self.assertRaisesRegex(ValueError, "^gso_background_contrast_failed$"),
        ):
            self._run_selection([208, 128, 48], Path(temporary))

    def test_exact_rerun_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            first_result = self._run_selection([208, 128], Path(first))
            second_result = self._run_selection([208, 128], Path(second))
            self.assertEqual(first_result, second_result)
            first_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(first) / "composited").glob("*.png")
            }
            second_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(second) / "composited").glob("*.png")
            }
            self.assertEqual(first_hashes, second_hashes)


if __name__ == "__main__":
    unittest.main()
