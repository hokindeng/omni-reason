from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline import config  # noqa: E402
from src.pipeline.contracts import ROOT_ENTRIES, publish_sample  # noqa: E402
from src.pipeline.geometry import (  # noqa: E402
    ProjectionResult,
    composite_reference_on_rgb,
    projection_visibility_facts,
    render_skeleton_frame,
)
from src.pipeline.pipeline import TaskPipeline  # noqa: E402
from src.pipeline.source import Candidate, extrinsic_iou, load_roster  # noqa: E402


class GeometryTests(unittest.TestCase):
    @staticmethod
    def projection() -> ProjectionResult:
        return ProjectionResult(
            pixels_xy=np.asarray(
                [
                    [-20.0, 50.0],
                    [20.0, 50.0],
                    [30.0, 45.0],
                    [40.0, 50.0],
                    [50.0, 55.0],
                    [60.0, 50.0],
                    [70.0, 45.0],
                    [80.0, 50.0],
                    [90.0, 55.0],
                ],
                dtype=np.float64,
            ),
            depth_m=np.ones(9, dtype=np.float64),
            finite=np.ones(9, dtype=bool),
        )

    def test_reference_is_white_outside_skeleton_and_composites_exact_marks(self) -> None:
        projection = self.projection()
        reference, facts = render_skeleton_frame(projection, width=100, height=100)
        self.assertEqual(
            facts,
            projection_visibility_facts(projection, width=100, height=100),
        )
        self.assertEqual(facts["visible_segments"], 7)
        background = np.asarray(config.BACKGROUND_RGB, dtype=np.uint8)
        marks = np.any(reference != background, axis=2)
        self.assertGreater(int(marks.sum()), 100)
        self.assertTrue(np.array_equal(reference[0, 0], background))

        input_frame = np.full((100, 100, 3), 73, dtype=np.uint8)
        target = composite_reference_on_rgb(input_frame, reference)
        self.assertTrue(np.array_equal(target[~marks], input_frame[~marks]))
        self.assertTrue(np.array_equal(target[marks], reference[marks]))

    def test_partly_offscreen_physical_links_are_not_background_rays(self) -> None:
        projection = self.projection()
        facts = projection_visibility_facts(projection, width=75, height=100)
        self.assertEqual(facts["visible_segments"], 5)

    def test_detached_visible_run_is_removed(self) -> None:
        projection = self.projection()
        projection.pixels_xy[4] = [-10.0, 50.0]
        facts = projection_visibility_facts(projection, width=100, height=100)
        self.assertEqual(facts["visible_segments"], 3)

    def test_wrong_chain_length_fails_closed(self) -> None:
        projection = ProjectionResult(
            pixels_xy=np.zeros((8, 2), dtype=np.float64),
            depth_m=np.ones(8, dtype=np.float64),
            finite=np.ones(8, dtype=bool),
        )
        with self.assertRaisesRegex(ValueError, "nine projected"):
            projection_visibility_facts(projection, 1280, 720)


class ContractTests(unittest.TestCase):
    @staticmethod
    def make_payload_fixture(sample: Path) -> None:
        sample.mkdir()
        for name in ROOT_ENTRIES - {"reference"}:
            (sample / name).write_bytes(b"task283")
        (sample / "reference").mkdir()
        (sample / config.REFERENCE_PATH).write_bytes(b"skeleton-reference")

    def test_encoded_overlay_checkpoint_detects_present_and_missing_marks(self) -> None:
        intended_input = np.full((100, 100, 3), 80, dtype=np.uint8)
        intended_target = intended_input.copy()
        intended_target[20:30, 40:50] = [255, 0, 0]
        observed_target = intended_input.copy()
        observed_target[20:30, 40:50] = [235, 6, 6]

        present = TaskPipeline._overlay_checkpoint_facts(
            intended_input, observed_target, intended_input, intended_target
        )
        missing = TaskPipeline._overlay_checkpoint_facts(
            intended_input, intended_input, intended_input, intended_target
        )
        self.assertEqual(present["expected_pixels"], 100)
        self.assertEqual(present["observed_changed_fraction"], 1.0)
        self.assertEqual(missing["observed_changed_fraction"], 0.0)

    def test_canonical_sample_ids_are_stable(self) -> None:
        self.assertEqual(
            TaskPipeline._sample_id(8),
            "Task_283_robot_skeleton_action_visualization_000000008",
        )

    def test_frozen_roster_is_task283_and_immutable(self) -> None:
        sources = load_roster()
        self.assertEqual(len(sources), 2782)
        self.assertEqual(len({source.source_id for source in sources}), len(sources))
        self.assertEqual(len({source.lab for source in sources}), 11)
        self.assertTrue(sources[0].video.version_id)
        self.assertGreaterEqual(extrinsic_iou(sources[0]), 0.0)
        record = json.loads(config.DEFAULT_ROSTER_PATH.read_text(encoding="utf-8"))
        self.assertEqual(record["schema_version"], "tv2v-task283-source-roster/1")

    def test_publish_refuses_any_remote_collision_before_writing(self) -> None:
        class CollisionClient:
            put_calls = 0

            @staticmethod
            def head_object(**kwargs):
                if kwargs["Key"].endswith("target_video.mp4"):
                    return {"ContentLength": 999, "Metadata": {"sha256": "0" * 64}}
                raise ClientError(
                    {"Error": {"Code": "404", "Message": "missing"}},
                    "HeadObject",
                )

            def put_object(self, **_kwargs):
                self.put_calls += 1

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample"
            self.make_payload_fixture(sample)
            client = CollisionClient()
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                publish_sample(
                    sample,
                    "s3://__OMNI_RV2V_BUCKET__/validation/task283",
                    s3_client=client,
                )
            self.assertEqual(client.put_calls, 0)

    def test_metadata_1_0_binds_reference_identity(self) -> None:
        sample_id = f"{config.TASK_ID}_{config.TASK_NAME}_000000001"
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "rv2v",
            },
            "source": {
                "dataset": "DROID 1.0.1",
                "split": "success",
                "sample_id": "episode@rows-0-59",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example.mp4",
            },
            "media": {
                "input": {"file": "input_video.mp4", "width": 1280, "height": 720, "fps": 15.0, "num_frames": 60},
                "target": {"file": "target_video.mp4", "width": 1280, "height": 720, "fps": 15.0, "num_frames": 60},
            },
            "reference": {
                "directory": "reference",
                "assets": [{
                    "path": config.REFERENCE_PATH,
                    "mime_type": "video/mp4",
                    "bytes": 123,
                    "sha256": "b" * 64,
                    "properties": {"width": 1280, "height": 720, "fps": 15.0, "num_frames": 60},
                }],
            },
            "pipeline": {
                "name": config.TASK_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": "a" * 40,
            },
            "optional": {"window": {"row_start": 0, "row_end": 59}},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit="a" * 40)
        changed = json.loads(json.dumps(metadata))
        changed["reference"]["assets"][0]["sha256"] = "c" * 64
        self.assertNotEqual(
            compute_sample_fingerprint(changed),
            metadata["identity"]["sample_fingerprint"],
        )

    def test_task_metadata_binds_skeleton_renderer_contract(self) -> None:
        source = load_roster()[0]
        candidate = Candidate(
            source=source,
            start_row=120,
            row_indices=tuple(range(120, 180)),
            visible_frame_fraction=1.0,
            minimum_visible_segments=3,
            minimum_projected_length_px=120.0,
            mean_projected_length_px=200.0,
            maximum_eef_closure_error_m=1e-8,
        )
        reference_asset = {
            "path": config.REFERENCE_PATH,
            "mime_type": "video/mp4",
            "bytes": 123,
            "sha256": "b" * 64,
            "properties": {"width": 1280, "height": 720, "fps": 15.0, "num_frames": 60},
        }
        pipeline = object.__new__(TaskPipeline)
        metadata = pipeline._metadata(
            TaskPipeline._sample_id(1), candidate, "a" * 40, reference_asset
        )
        self.assertEqual(metadata["task"]["modality"], "rv2v")
        self.assertEqual(metadata["reference"]["assets"], [reference_asset])
        renderer = metadata["optional"]["skeleton_visualization"]
        self.assertEqual(renderer["background_rgb"], list(config.BACKGROUND_RGB))
        self.assertEqual(renderer["link_rgb"], [list(value) for value in config.LINK_RGB])
        self.assertEqual(
            renderer["minimum_visible_frame_fraction"],
            config.MIN_VISIBLE_FRAME_FRACTION,
        )


if __name__ == "__main__":
    unittest.main()
