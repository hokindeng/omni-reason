from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import TaskPipeline, _raw_marker_summary  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    GlobeRenderer,
    inverse_projection,
    project_coordinate,
)
from src.pipeline.source import Candidate  # noqa: E402


def candidate(index: int = 0) -> Candidate:
    return Candidate(
        index=index,
        geoname_id=3413829,
        name="Reykjavík",
        latitude=64.13548,
        longitude=-21.89541,
        feature_code="PPLC",
        country_code="IS",
        population=118918,
        spatial_cell="30:31",
        split="train",
        equal_area_band=11,
        longitude_band=5,
    )


class PipelineTests(unittest.TestCase):
    def test_coordinate_text_is_fixed_width_and_signed(self) -> None:
        self.assertEqual(
            candidate().coordinate_text,
            "LAT +64.135480°   LON -021.895410°",
        )

    def test_projection_is_visible_for_exactly_half_rotation(self) -> None:
        visible = 0
        for frame_index in range(80):
            is_visible, x, y = project_coordinate(
                candidate().latitude, candidate().longitude, frame_index
            )
            visible += int(is_visible)
            if is_visible:
                latitude, longitude = inverse_projection(x, y, frame_index)
                self.assertAlmostEqual(latitude, candidate().latitude, places=10)
                wrapped_error = ((longitude - candidate().longitude + 180) % 360) - 180
                self.assertAlmostEqual(wrapped_error, 0.0, places=10)
        self.assertEqual(visible, 40)

    def test_renderer_changes_only_the_exact_ring_mask(self) -> None:
        longitude = np.linspace(0, 1, 360, dtype=np.float32)
        latitude = np.linspace(0, 1, 180, dtype=np.float32)[:, None]
        texture = np.zeros((180, 360, 3), dtype=np.uint8)
        texture[:, :, 0] = np.rint(30 + 30 * latitude).astype(np.uint8)
        texture[:, :, 1] = np.rint(90 + 80 * longitude).astype(np.uint8)
        texture[:, :, 2] = 210
        renderer = GlobeRenderer(
            Image.fromarray(texture),
            ROOT / "assets" / "RobotoMono-wght.ttf",
        )
        records = []
        for frame_index in range(80):
            input_frame, target_frame, record = renderer.frame_pair(
                candidate(), frame_index
            )
            records.append(record)
            changed = np.any(input_frame != target_frame, axis=2)
            self.assertEqual(int(np.count_nonzero(changed)), record.changed_ring_pixels)
            self.assertEqual(record.changed_outside_ring_pixels, 0)
        summary = _raw_marker_summary(records)
        self.assertEqual(summary["visible_frames"], 40)
        self.assertEqual(summary["hidden_frames"], 40)
        self.assertLessEqual(
            summary["max_center_quantization_error_px"], math.sqrt(0.5)
        )

    def test_selection_is_canonical_not_argument_order(self) -> None:
        values = tuple(
            Candidate(
                index=index,
                geoname_id=100 + index,
                name=str(index),
                latitude=0.0,
                longitude=float(index),
                feature_code="PPL",
                country_code="ZZ",
                population=15000,
                spatial_cell=f"18:{index}",
                split="train",
                equal_area_band=6,
                longitude_band=6,
            )
            for index in range(5)
        )
        selected = TaskPipeline.select(
            values,
            num_samples=None,
            sample_indices=None,
            geoname_ids=(104, 101),
        )
        self.assertEqual([item.geoname_id for item in selected], [101, 104])


if __name__ == "__main__":
    unittest.main()
