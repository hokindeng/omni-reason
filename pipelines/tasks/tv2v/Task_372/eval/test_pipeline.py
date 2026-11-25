from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.catalog import (
    balanced_segment_ranges,
    build_inventory,
    catalog,
    select_candidates,
    validate_inventory,
)
from src.pipeline.config import COLOR_SCALE_ANCHORS, DEFAULT_CONFIG, PROMPT
from src.pipeline.render import decode_depth, depth_to_turbo
from src.pipeline.sources import SourceArchiveCache


class Task372ContractTests(unittest.TestCase):
    def source_row(self, frame_count: int = 356) -> dict[str, object]:
        return {
            "source_id": "House/Data_omni/P0000",
            "environment": "House",
            "motion": "omni",
            "trajectory": "P0000",
            "archives": {
                "image": {
                    "path": "House/Data_omni/P0000/image_lcam_front.zip",
                    "bytes": 143_093_246,
                    "sha256": "8d40a766bb69d2adecd85df02b2a089b8483b0b84978a81bc672699eaa181746",
                    "git_blob_oid": "1" * 40,
                },
                "depth": {
                    "path": "House/Data_omni/P0000/depth_lcam_front.zip",
                    "bytes": 94_568_641,
                    "sha256": "db7834aae6c2a07dedd32bdd0bb5c9d0f3b9c7ef18bc953edb0eb8afc7e01ddc",
                    "git_blob_oid": "2" * 40,
                },
            },
            "paired_frame_count": frame_count,
            "first_frame_id": 0,
            "last_frame_id": frame_count - 1,
        }

    def test_frozen_config(self) -> None:
        DEFAULT_CONFIG.validate()
        self.assertEqual(
            PROMPT,
            "Convert this front-camera RGB video into a synchronized color-coded "
            "metric-depth video. Use one fixed distance scale in every frame: 0.5 m "
            "is dark purple (RGB 48, 18, 59), 10 m is blue (RGB 70, 102, 221), "
            "20 m is cyan (RGB 42, 185, 238), 30 m is green (RGB 47, 241, 155), "
            "40 m is yellow-green (RGB 161, 253, 61), 50 m is yellow "
            "(RGB 236, 209, 58), 60 m is orange (RGB 251, 129, 34), 70 m is red "
            "(RGB 210, 49, 5), and 80 m is dark red (RGB 122, 4, 3). Assign every "
            "depth between these points the intermediate color at the same relative "
            "position along this continuous scale, clamp nearer or farther valid "
            "depths to the endpoint colors, render invalid or non-positive depth as "
            "black, and preserve viewpoint, pixel alignment, frame order, frame "
            "rate, and timing.",
        )
        self.assertNotIn("OpenCV", PROMPT)
        self.assertNotIn("TURBO", PROMPT)
        self.assertEqual((DEFAULT_CONFIG.minimum_depth_m, DEFAULT_CONFIG.maximum_depth_m), (0.5, 80.0))
        self.assertEqual((DEFAULT_CONFIG.width, DEFAULT_CONFIG.height, DEFAULT_CONFIG.fps), (640, 640, 10.0))
        self.assertEqual(DEFAULT_CONFIG.pipeline_version, "0.2.2")
        self.assertEqual((DEFAULT_CONFIG.input_crf, DEFAULT_CONFIG.target_crf), (16, 18))

    def test_source_cache_uses_explicit_work_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with SourceArchiveCache("s3://__OMNI_TV2V_BUCKET__/raw/task372", work_root=root) as cache:
                cache_path = Path(cache._temporary.name)
                self.assertEqual(cache_path.parent, root)
                self.assertTrue(cache_path.is_dir())
            self.assertFalse(cache_path.exists())

    def test_balanced_segments_cover_once(self) -> None:
        for count in (49, 50, 99, 100, 101, 356, 8_003):
            ranges = balanced_segment_ranges(count)
            if count < 50:
                self.assertEqual(ranges, ())
                continue
            flattened = [value for start, end in ranges for value in range(start, end)]
            self.assertEqual(flattened, list(range(count)))
            self.assertTrue(all(50 <= end - start <= 100 for start, end in ranges))

    def test_real_house_catalog_shape(self) -> None:
        inventory = build_inventory([self.source_row()], complete_population=False)
        validate_inventory(inventory, require_complete=False, require_raw_identity=False)
        candidates = catalog(inventory)
        self.assertEqual([candidate.num_frames for candidate in candidates], [89, 89, 89, 89])
        self.assertEqual(candidates[-1].frame_ids, tuple(range(267, 356)))
        self.assertEqual(select_candidates(candidates, num_samples=2, candidate_indices=None), candidates[:2])

    def test_inventory_rejects_pairing_gap(self) -> None:
        row = self.source_row()
        row["paired_frame_count"] = 355
        with self.assertRaisesRegex(ValueError, "paired frame count drift"):
            build_inventory([row], complete_population=False)

    def test_packed_depth_round_trip(self) -> None:
        source = np.linspace(0.25, 120.0, 640 * 640, dtype="<f4").reshape(640, 640)
        packed = source[..., np.newaxis].view("u1")
        payload = io.BytesIO()
        Image.fromarray(packed, mode="RGBA").save(payload, format="PNG")
        observed = decode_depth(payload.getvalue())
        np.testing.assert_array_equal(observed, source)

    def test_fixed_turbo_and_invalid_black(self) -> None:
        depth = np.full((640, 640), 0.5, dtype=np.float32)
        depth[0, 0] = 80.0
        depth[0, 1] = 120.0
        depth[0, 2] = 0.25
        depth[0, 3] = 0.0
        depth[0, 4] = np.nan
        rendered = depth_to_turbo(depth)
        endpoints = cv2.applyColorMap(np.asarray([[0, 255]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0, :, ::-1]
        np.testing.assert_array_equal(rendered[1, 1], endpoints[0])
        np.testing.assert_array_equal(rendered[0, 0], endpoints[1])
        np.testing.assert_array_equal(rendered[0, 1], endpoints[1])
        np.testing.assert_array_equal(rendered[0, 2], endpoints[0])
        np.testing.assert_array_equal(rendered[0, 3], [0, 0, 0])
        np.testing.assert_array_equal(rendered[0, 4], [0, 0, 0])

    def test_prompt_color_anchors_match_renderer(self) -> None:
        depth = np.full((640, 640), 0.5, dtype=np.float32)
        for column, (depth_m, expected_rgb, color_name) in enumerate(COLOR_SCALE_ANCHORS):
            depth[0, column] = depth_m
            self.assertIn(f"{depth_m:g} m is {color_name}", PROMPT)
            self.assertIn(f"RGB {expected_rgb[0]}, {expected_rgb[1]}, {expected_rgb[2]}", PROMPT)
        rendered = depth_to_turbo(depth)
        for column, (_, expected_rgb, _) in enumerate(COLOR_SCALE_ANCHORS):
            np.testing.assert_array_equal(rendered[0, column], expected_rgb)

    def test_metadata_fingerprint_ignores_pipeline_commit(self) -> None:
        base = {
            "schema_version": "1.2",
            "sample_id": "sample",
            "task": {"id": "Task_372", "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
            "source": {"dataset": "TartanGround", "split": "omni", "sample_id": "House/Data_omni/P0000", "uri": "s3://__OMNI_TV2V_BUCKET__/raw/source#frames=0..49"},
            "media": {
                "input": {"file": "input_video.mp4", "width": 640, "height": 640, "fps": 10.0, "num_frames": 50},
                "target": {"file": "target_video.mp4", "width": 640, "height": 640, "fps": 10.0, "num_frames": 50},
            },
            "pipeline": {"name": DEFAULT_CONFIG.pipeline_name, "version": "0.1.0", "commit": "a" * 40},
            "optional": {"candidate_index": 0},
            "identity": {"sample_fingerprint": "0" * 64},
        }
        fingerprint = compute_sample_fingerprint(base)
        base["identity"]["sample_fingerprint"] = fingerprint
        validate_metadata(base, expected_commit="a" * 40, require_1_2=True)
        base["pipeline"]["commit"] = "b" * 40
        self.assertEqual(compute_sample_fingerprint(base), fingerprint)


if __name__ == "__main__":
    unittest.main()
