"""Synthetic contract and geometry tests for the formal Task_145 pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.geometry import clip_near, depth_visible_segments, projected_segments
from src.pipeline.mapping import (
    mapped_prompt,
    object_box_color_mapping,
    validate_mapped_prompt,
)
from src.pipeline.pipeline import Task145Pipeline


class GeometryTest(unittest.TestCase):
    def test_near_plane_intersection(self) -> None:
        clipped = clip_near(
            np.asarray([0.0, 0.0, 0.0]), np.asarray([1.0, 0.0, 1.0]), 0.05
        )
        self.assertIsNotNone(clipped)
        self.assertAlmostEqual(clipped[0][2], 0.05)

    def test_object_with_fewer_than_two_front_corners_is_suppressed(self) -> None:
        corners = np.tile(np.asarray([0.0, 0.0, 0.01]), (8, 1))
        corners[0] = [0.0, 0.0, 1.0]
        intrinsics = np.asarray([[40, 0, 32], [0, 40, 24], [0, 0, 1]], dtype=float)
        self.assertEqual(projected_segments(corners, intrinsics, 64, 48, 0.05), [])

    def test_depth_hides_edge_behind_observed_surface(self) -> None:
        corners = np.asarray(
            [[-0.5, 0.5, 2], [-0.5, -0.5, 2], [0.5, -0.5, 2], [0.5, 0.5, 2],
             [-0.5, 0.5, 3], [-0.5, -0.5, 3], [0.5, -0.5, 3], [0.5, 0.5, 3]],
            dtype=float,
        )
        intrinsics = np.asarray([[40, 0, 32], [0, 40, 24], [0, 0, 1]], dtype=float)
        depth = np.full((48, 64), 1.0, dtype=float)
        segments, ratio, visible = depth_visible_segments(
            corners, intrinsics, depth, 0.05, 0.15, 0.05, 0.10, 20
        )
        self.assertEqual(segments, [])
        self.assertEqual(visible, 0)
        self.assertEqual(ratio, 0.0)


class PipelineTest(unittest.TestCase):
    def test_segment_limit_is_twenty_seconds_at_output_fps(self) -> None:
        from src.pipeline.config import FPS, SEGMENT_FRAME_LIMIT, SEGMENT_SECONDS

        self.assertEqual(SEGMENT_FRAME_LIMIT, FPS * SEGMENT_SECONDS)
        self.assertEqual(SEGMENT_SECONDS, 20)

    def test_prompt_maps_official_object_identity_to_exact_color(self) -> None:
        objects = [
            {
                "uid": "official-uid",
                "label": "sofa",
                "objectId": 7,
                "segments": {"obbAligned": {"centroid": [1.25, -2.5, 0.75]}},
            },
            {
                "uid": "second-official-uid",
                "label": "sofa",
                "objectId": 7,
                "segments": {"obbAligned": {"centroid": [3.0, 4.0, 5.0]}},
            },
        ]
        mapping = object_box_color_mapping(objects)
        prompt = mapped_prompt(mapping)
        self.assertIn(
            'annotation[0] label="sofa" objectId=7 uid="official-uid"', prompt
        )
        self.assertIn("centroid_xyz_m=[1.250000, -2.500000, 0.750000]", prompt)
        self.assertIn("RGB(230, 25, 75) #E6194B", prompt)
        self.assertIn(
            'annotation[1] label="sofa" objectId=7 uid="second-official-uid"', prompt
        )
        validate_mapped_prompt(prompt, mapping)
        with self.assertRaisesRegex(ValueError, "does not exactly match"):
            validate_mapped_prompt(prompt.replace("#E6194B", "#000000"), mapping)

    def test_four_file_output_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task145-test-") as temporary_name:
            root = Path(temporary_name)
            archives = root / "archives"
            archive_path = archives / "Training" / "00000001.zip"
            archive_path.parent.mkdir(parents=True)
            source = root / "fixture"
            frames = source / "00000001_frames"
            rgb_dir = frames / "lowres_wide"
            intrinsics_dir = frames / "lowres_wide_intrinsics"
            depth_dir = frames / "lowres_depth"
            rgb_dir.mkdir(parents=True)
            intrinsics_dir.mkdir()
            depth_dir.mkdir()
            for index, timestamp in enumerate(("0.000", "0.200")):
                image = np.full((48, 64, 3), 30 + index * 10, dtype=np.uint8)
                cv2.imwrite(str(rgb_dir / f"00000001_{timestamp}.png"), image)
                cv2.imwrite(
                    str(depth_dir / f"00000001_{timestamp}.png"),
                    np.full((48, 64), 2000, dtype=np.uint16),
                )
                (intrinsics_dir / f"00000001_{timestamp}.pincam").write_text(
                    "64 48 40 40 32 24\n"
                )
            (frames / "lowres_wide.traj").write_text(
                "0.000 0 0 0 0 0 0\n0.200 0 0 0 0 0 0\n"
            )
            annotation = {
                "data": [
                    {
                        "uid": "fixture-sofa-uid",
                        "label": "sofa",
                        "objectId": 2,
                        "segments": {
                            "obbAligned": {
                                "axesLengths": [1.0, 1.0, 1.0],
                                "centroid": [0.0, 0.0, 2.0],
                                "normalizedAxes": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                            }
                        }
                    }
                ]
            }
            (source / "00000001_3dod_annotation.json").write_text(json.dumps(annotation))
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for item in sorted(source.rglob("*")):
                    if item.is_file():
                        archive.write(item, item.relative_to(source))

            selected = [
                {
                    "video_id": f"{index + 1:08d}",
                    "fold": "Training",
                    "content_length": archive_path.stat().st_size if index == 0 else 1,
                    "etag": f"etag-{index}",
                }
                for index in range(1000)
            ]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"requested_count": 1000, "selected": selected}))
            output = root / "output"
            commit = "a" * 40
            pipeline = Task145Pipeline(manifest, archives, output, commit=commit)
            self.assertEqual(
                pipeline.run(num_samples=1), {"processed": 1, "skipped": 0, "failed": 0}
            )
            sample = output / "Task_145_indoor_3d_object_box_visualization_000000000"
            validate_sample(sample, commit)
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["pipeline"]["commit"], commit)
            mapping = metadata["optional"]["object_box_color_mapping"]
            self.assertEqual(mapping[0]["label"], "sofa")
            self.assertEqual(mapping[0]["object_id"], 2)
            self.assertEqual(mapping[0]["box_color_rgb"], [230, 25, 75])
            self.assertEqual(
                (sample / "prompt.txt").read_text().strip(), mapped_prompt(mapping)
            )
            self.assertEqual(
                pipeline.run(num_samples=1), {"processed": 0, "skipped": 1, "failed": 0}
            )
            input_video = cv2.VideoCapture(str(sample / "input_video.mp4"))
            target_video = cv2.VideoCapture(str(sample / "target_video.mp4"))
            ok_input, input_frame = input_video.read()
            ok_target, target_frame = target_video.read()
            input_video.release()
            target_video.release()
            self.assertTrue(ok_input and ok_target)
            self.assertGreater(np.abs(input_frame.astype(int) - target_frame.astype(int)).sum(), 0)


if __name__ == "__main__":
    unittest.main()
