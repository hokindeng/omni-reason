from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import imageio.v2 as imageio
import numpy as np
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))

from core import (  # noqa: E402
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)
from src.pipeline import config  # noqa: E402
from src.pipeline.carry_forward import (  # noqa: E402
    PAYLOAD_FILES,
    SCHEMA as CARRY_FORWARD_SCHEMA,
    digest_json,
)
from src.pipeline.contracts import (  # noqa: E402
    ROOT_ENTRIES,
    file_sha256,
    publish_sample,
)
from src.pipeline.geometry import (  # noqa: E402
    ProjectionResult,
    eef_axis_points_base,
    eef_visibility_facts,
    overlay_eef_on_rgb,
    project_base_points,
    render_eef_frame,
)
from src.pipeline.source import (  # noqa: E402
    Candidate,
    ObjectSpec,
    SourceSpec,
    load_roster,
)
from src.pipeline.pipeline import TaskPipeline  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_axis_points_follow_pose_rotation(self) -> None:
        pose = np.asarray([1.0, 2.0, 3.0, 0.0, 0.0, np.pi / 2])
        points = eef_axis_points_base(pose, axis_length_m=0.08)
        np.testing.assert_allclose(points[0], [1.0, 2.0, 3.0], atol=1e-12)
        np.testing.assert_allclose(points[1], [1.0, 2.08, 3.0], atol=1e-12)
        np.testing.assert_allclose(points[2], [0.92, 2.0, 3.0], atol=1e-12)
        np.testing.assert_allclose(points[3], [1.0, 2.0, 3.08], atol=1e-12)

    def test_projection_identity_camera(self) -> None:
        points = np.asarray([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
        intrinsics = np.asarray([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
        projected = project_base_points(points, np.zeros(6), intrinsics)
        np.testing.assert_allclose(projected.pixels_xy, [[50.0, 40.0], [60.0, 40.0]])
        self.assertTrue(np.all(projected.finite))

    def test_renderer_is_white_outside_sparse_axes(self) -> None:
        projection = ProjectionResult(
            pixels_xy=np.asarray([[50.0, 50.0], [70.0, 50.0], [50.0, 70.0], [35.0, 35.0]]),
            depth_m=np.ones(4),
            finite=np.ones(4, dtype=bool),
        )
        frame, facts = render_eef_frame(projection, width=100, height=100)
        self.assertEqual(
            facts, eef_visibility_facts(projection, width=100, height=100)
        )
        self.assertEqual(frame.shape, (100, 100, 3))
        self.assertEqual(facts["visible_axes"], 3)
        self.assertTrue(np.array_equal(frame[0, 0], config.BACKGROUND_RGB))
        nonwhite = np.any(frame != np.asarray(config.BACKGROUND_RGB), axis=2)
        self.assertGreater(int(nonwhite.sum()), 10)
        self.assertLess(int(nonwhite.sum()), 500)

        source = np.full((100, 100, 3), 73, dtype=np.uint8)
        overlaid, overlay_facts = overlay_eef_on_rgb(source, projection)
        self.assertEqual(overlay_facts, facts)
        self.assertTrue(np.array_equal(overlaid[0, 0], source[0, 0]))
        self.assertGreater(int(np.any(overlaid != source, axis=2).sum()), 10)


class ContractTests(unittest.TestCase):
    @staticmethod
    def make_payload_fixture(sample: Path) -> None:
        sample.mkdir()
        for name in ROOT_ENTRIES - {"reference"}:
            (sample / name).write_bytes(b"task284")
        (sample / "reference").mkdir()
        (sample / config.REFERENCE_PATH).write_bytes(b"eef-reference")

    def test_sparse_encoded_eef_overlay_is_validated_locally(self) -> None:
        intended_input = np.full((720, 1280, 3), 80, dtype=np.uint8)
        intended_target = intended_input.copy()
        intended_target[100:105, 200:205] = [255, 0, 0]
        observed_input = intended_input.copy()
        observed_target = intended_input.copy()
        observed_target[100:105, 200:205] = [235, 6, 6]

        facts = TaskPipeline._overlay_checkpoint_facts(
            observed_input, observed_target, intended_input, intended_target
        )

        self.assertEqual(facts["expected_pixels"], 25)
        self.assertEqual(facts["observed_changed_fraction"], 1.0)
        self.assertLess(facts["decoded_target_error"], 48.0)
        self.assertGreater(facts["target_error_advantage"], 12.0)

    def test_synthetic_five_part_sample_generation(self) -> None:
        object_spec = ObjectSpec(
            bucket="__OMNI_TV2V_BUCKET__",
            key="raw/task284/fixture",
            version_id="fixture-version",
            bytes=1,
            sha256="d" * 64,
        )
        source = SourceSpec(
            source_id="fixture-source",
            lab="fixture-lab",
            episode="fixture-episode",
            camera_serial="fixture-camera",
            camera_role="ext1_left",
            video_width=100,
            video_height=100,
            intrinsic_matrix=((100.0, 0.0, 50.0), (0.0, 100.0, 50.0), (0.0, 0.0, 1.0)),
            intrinsic_source="fixture-intrinsics",
            camera_to_base_xyz_euler=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            extrinsic_source="fixture-extrinsics",
            video=object_spec,
            trajectory=object_spec,
        )
        candidate = Candidate(
            source=source,
            start_row=0,
            row_indices=tuple(range(config.FRAMES_PER_WINDOW)),
            visible_frame_fraction=1.0,
            minimum_visible_axes=3,
            minimum_projected_axis_length_px=8.0,
            mean_projected_axis_length_px=8.0,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_video = root / "source.mp4"
            h5_path = root / "trajectory.h5"
            inputs = [
                np.full((100, 100, 3), (40, 80, 120), dtype=np.uint8)
                for _ in range(config.FRAMES_PER_WINDOW)
            ]
            TaskPipeline._write_video(source_video, inputs)
            with h5py.File(h5_path, "w") as handle:
                handle.create_dataset(
                    "observation/robot_state/cartesian_position",
                    data=np.tile(
                        np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                        (config.FRAMES_PER_WINDOW, 1),
                    ),
                )
            pipeline = object.__new__(TaskPipeline)
            pipeline.output_root = root / "output"
            sample_id = TaskPipeline._sample_id(1)
            sample, resumed, _validation = pipeline._write_candidate(
                sample_id, candidate, source_video, h5_path, "a" * 40
            )
            self.assertFalse(resumed)
            result = validate_sample_directory(sample, expected_commit="a" * 40)
            self.assertEqual(result["reference_object_count"], 1)
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["reference"]["assets"][0]["path"], config.REFERENCE_PATH)
            reference_reader = imageio.get_reader(sample / config.REFERENCE_PATH)
            target_reader = imageio.get_reader(sample / "target_video.mp4")
            input_reader = imageio.get_reader(sample / "input_video.mp4")
            try:
                reference = np.asarray(reference_reader.get_data(0))
                target = np.asarray(target_reader.get_data(0))
                input_frame = np.asarray(input_reader.get_data(0))
            finally:
                reference_reader.close()
                target_reader.close()
                input_reader.close()
            self.assertGreater(float(reference.mean()), 240.0)
            changed_pixels = np.max(
                np.abs(target.astype(np.int16) - input_frame.astype(np.int16)),
                axis=2,
            )
            self.assertGreater(int((changed_pixels >= 12).sum()), 20)

    def test_audited_carry_forward_preserves_media_bytes_with_new_provenance(self) -> None:
        object_spec = ObjectSpec(
            bucket="__OMNI_TV2V_BUCKET__",
            key="raw/task284/carry-fixture",
            version_id="fixture-version",
            bytes=1,
            sha256="d" * 64,
        )
        source = SourceSpec(
            source_id="carry-fixture-source",
            lab="fixture-lab",
            episode="fixture-episode",
            camera_serial="fixture-camera",
            camera_role="ext1_left",
            video_width=100,
            video_height=100,
            intrinsic_matrix=(
                (100.0, 0.0, 50.0),
                (0.0, 100.0, 50.0),
                (0.0, 0.0, 1.0),
            ),
            intrinsic_source="fixture-intrinsics",
            camera_to_base_xyz_euler=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            extrinsic_source="fixture-extrinsics",
            video=object_spec,
            trajectory=object_spec,
        )
        candidate = Candidate(
            source=source,
            start_row=0,
            row_indices=tuple(range(config.FRAMES_PER_WINDOW)),
            visible_frame_fraction=1.0,
            minimum_visible_axes=3,
            minimum_projected_axis_length_px=8.0,
            mean_projected_axis_length_px=8.0,
        )
        old_commit, new_commit = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_video = root / "source.mp4"
            h5_path = root / "trajectory.h5"
            inputs = [
                np.full((100, 100, 3), (40, 80, 120), dtype=np.uint8)
                for _ in range(config.FRAMES_PER_WINDOW)
            ]
            TaskPipeline._write_video(source_video, inputs)
            with h5py.File(h5_path, "w") as handle:
                handle.create_dataset(
                    "observation/robot_state/cartesian_position",
                    data=np.tile(
                        np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                        (config.FRAMES_PER_WINDOW, 1),
                    ),
                )
            old_pipeline = object.__new__(TaskPipeline)
            old_pipeline.output_root = root / "old"
            sample_id = TaskPipeline._sample_id(1)
            old_sample, _, _old_validation = old_pipeline._write_candidate(
                sample_id, candidate, source_video, h5_path, old_commit
            )
            file_records = {
                relative: {
                    "bytes": (old_sample / relative).stat().st_size,
                    "sha256": file_sha256(old_sample / relative),
                    "etag": '"' + "e" * 32 + '"',
                    "source_version_id": f"source-{relative}",
                    "archive_version_id": f"archive-{relative}",
                }
                for relative in PAYLOAD_FILES
            }
            manifest = {
                "schema_version": CARRY_FORWARD_SCHEMA,
                "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
                "source_pipeline_commit": old_commit,
                "source_pipeline_version": config.PIPELINE_VERSION,
                "repair_audit": {
                    "audit_digest": "f" * 64,
                    "archive_prefix": "s3://__OMNI_RV2V_BUCKET__/archive/task284/",
                    "source_prefix": config.FINAL_S3_URI,
                },
                "sample_count": 1,
                "samples": [{"sample_id": sample_id, "files": file_records}],
            }
            manifest["manifest_digest"] = digest_json(manifest)
            manifest_path = root / "carry-forward.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            pipeline = TaskPipeline({
                "output_root": root / "new",
                "carry_forward_root": root / "old",
                "carry_forward_manifest": manifest_path,
            })
            deterministic_inputs = pipeline._read_rows(source_video, candidate.row_indices)
            references, targets = pipeline._render(
                candidate, h5_path, deterministic_inputs
            )

            new_sample, resumed, _new_validation = pipeline._write_carry_forward_candidate(
                sample_id,
                candidate,
                deterministic_inputs,
                references,
                targets,
                new_commit,
                pipeline.carry_forward_samples[sample_id],
            )

            self.assertFalse(resumed)
            validate_sample_directory(new_sample, expected_commit=new_commit)
            metadata = json.loads((new_sample / "metadata.json").read_text())
            provenance = metadata["optional"]["carry_forward"]
            self.assertEqual(provenance["source_pipeline_commit"], old_commit)
            self.assertEqual(provenance["repair_audit"]["audit_digest"], "f" * 64)
            for relative in PAYLOAD_FILES - {"metadata.json"}:
                self.assertEqual(
                    (old_sample / relative).stat().st_ino,
                    (new_sample / relative).stat().st_ino,
                )

    def test_source_batch_decodes_video_and_loads_h5_once(self) -> None:
        object_spec = ObjectSpec(
            bucket="__OMNI_TV2V_BUCKET__", key="fixture", version_id="v1",
            bytes=1, sha256="d" * 64,
        )
        source = SourceSpec(
            source_id="batch-source", lab="lab", episode="episode",
            camera_serial="camera", camera_role="ext1_left",
            video_width=32, video_height=32,
            intrinsic_matrix=(
                (32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0),
            ),
            intrinsic_source="fixture",
            camera_to_base_xyz_euler=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            extrinsic_source="fixture", video=object_spec, trajectory=object_spec,
        )
        candidates = [
            Candidate(
                source=source, start_row=start,
                row_indices=tuple(range(start, start + config.FRAMES_PER_WINDOW)),
                visible_frame_fraction=1.0, minimum_visible_axes=3,
                minimum_projected_axis_length_px=8.0,
                mean_projected_axis_length_px=8.0,
            )
            for start in (0, config.FRAMES_PER_WINDOW)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "source.mp4"
            h5_path = root / "trajectory.h5"
            TaskPipeline._write_video(video, [
                np.full((32, 32, 3), index % 255, dtype=np.uint8)
                for index in range(config.FRAMES_PER_WINDOW * 2)
            ])
            with h5py.File(h5_path, "w") as handle:
                handle.create_dataset(
                    "observation/robot_state/cartesian_position",
                    data=np.tile(
                        np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                        (config.FRAMES_PER_WINDOW * 2, 1),
                    ),
                )
            with patch(
                "src.pipeline.pipeline.imageio.get_reader", wraps=imageio.get_reader
            ) as get_reader, patch(
                "src.pipeline.pipeline.h5py.File", wraps=h5py.File
            ) as h5_file:
                prepared = list(TaskPipeline._prepare_source_candidates(
                    video, h5_path, list(enumerate(candidates, start=1))
                ))

            self.assertEqual([item[0] for item in prepared], [1, 2])
            self.assertEqual(get_reader.call_count, 1)
            self.assertEqual(h5_file.call_count, 1)

    def test_bounded_gate_b_discovery_stops_after_first_n_candidates(self) -> None:
        sources = list(load_roster()[:3])
        pipeline = object.__new__(TaskPipeline)
        pipeline.sources = sources
        pipeline.num_samples = 2
        pipeline.dry_run = True
        pipeline._paths = lambda source: (
            Path(f"{source.source_id}.mp4"),
            Path(f"{source.source_id}.h5"),
        )

        def discover(source, _video, _trajectory):
            candidate = Candidate(
                source=source,
                start_row=0,
                row_indices=tuple(range(config.FRAMES_PER_WINDOW)),
                visible_frame_fraction=1.0,
                minimum_visible_axes=3,
                minimum_projected_axis_length_px=8.0,
                mean_projected_axis_length_px=8.0,
            )
            return [candidate], {"source_id": source.source_id, "eligible_windows": 1}

        with patch(
            "src.pipeline.pipeline.discover_candidates", side_effect=discover
        ) as discover_mock:
            report = pipeline.run()

        self.assertEqual(discover_mock.call_count, 2)
        self.assertEqual(report["source_count"], 3)
        self.assertEqual(report["scanned_source_count"], 2)
        self.assertFalse(report["candidate_discovery_complete"])
        self.assertEqual(report["candidate_count"], 2)
        self.assertEqual(report["selected_count"], 2)
        self.assertEqual(
            [item["source_id"] for item in report["roster"]],
            [source.source_id for source in sources[:2]],
        )

    def test_parallel_local_failure_never_publishes_later_sample(self) -> None:
        source = load_roster()[0]
        candidates = [
            Candidate(
                source=source, start_row=start,
                row_indices=tuple(range(start, start + config.FRAMES_PER_WINDOW)),
                visible_frame_fraction=1.0, minimum_visible_axes=3,
                minimum_projected_axis_length_px=8.0,
                mean_projected_axis_length_px=8.0,
            )
            for start in (0, config.FRAMES_PER_WINDOW)
        ]
        pipeline = object.__new__(TaskPipeline)
        pipeline.sources = [source]
        pipeline.num_samples = None
        pipeline.dry_run = False
        pipeline.workers = 2
        pipeline.publish_uri = "s3://__OMNI_RV2V_BUCKET__/final/task284"
        pipeline.carry_forward_samples = {}
        pipeline.output_root = Path("/unused")
        pipeline._paths = lambda _source: (Path("video"), Path("trajectory"))
        pipeline._repository_root = lambda: Path(".")
        pipeline._validate_publish_uri = lambda _commit, _root: None
        dummy = [np.zeros((1, 1, 3), dtype=np.uint8)] * config.FRAMES_PER_WINDOW
        pipeline._prepare_source_candidates = lambda *_args: iter([
            (1, candidates[0], dummy, dummy, dummy),
            (2, candidates[1], dummy, dummy, dummy),
        ])

        def fail_first(sample_id, *_args):
            if sample_id.endswith("000000001"):
                time.sleep(0.05)
                raise ValueError("first sample failed")
            return Path("/later/sample"), False, {"fingerprint": "later"}

        pipeline._write_prepared_candidate = fail_first
        with patch(
            "src.pipeline.pipeline.discover_candidates",
            return_value=(candidates, {"source": "fixture"}),
        ), patch(
            "src.pipeline.pipeline.resolve_clean_commit", return_value="a" * 40
        ), patch("src.pipeline.pipeline.publish_sample") as publish:
            with self.assertRaisesRegex(ValueError, "first sample failed"):
                pipeline.run()

        publish.assert_not_called()

    def test_missing_encoded_eef_overlay_fails_local_visibility_facts(self) -> None:
        intended_input = np.full((720, 1280, 3), 80, dtype=np.uint8)
        intended_target = intended_input.copy()
        intended_target[100:105, 200:205] = [255, 0, 0]

        facts = TaskPipeline._overlay_checkpoint_facts(
            intended_input, intended_input, intended_input, intended_target
        )

        self.assertEqual(facts["observed_changed_fraction"], 0.0)
        self.assertLess(facts["target_error_advantage"], 12.0)

    def test_semantic_plan_accepts_permitted_leading_invisible_frames(self) -> None:
        white = np.full((100, 100, 3), config.BACKGROUND_RGB, dtype=np.uint8)
        marked = white.copy()
        marked[40:50, 40:50] = [255, 0, 0]
        references = [white.copy() for _ in range(2)] + [
            marked.copy() for _ in range(config.FRAMES_PER_WINDOW - 2)
        ]

        checkpoints, visible = TaskPipeline._semantic_checkpoint_plan(references)

        self.assertEqual(visible, frozenset(range(2, config.FRAMES_PER_WINDOW)))
        self.assertEqual(checkpoints, (0, 1, 2, 30, 31, 59))

    def test_semantic_plan_rejects_too_many_invisible_frames(self) -> None:
        white = np.full((100, 100, 3), config.BACKGROUND_RGB, dtype=np.uint8)
        marked = white.copy()
        marked[40:50, 40:50] = [255, 0, 0]
        minimum_visible = int(
            np.ceil(config.FRAMES_PER_WINDOW * config.MIN_VISIBLE_FRAME_FRACTION)
        )
        references = [marked.copy() for _ in range(minimum_visible - 1)] + [
            white.copy()
            for _ in range(config.FRAMES_PER_WINDOW - minimum_visible + 1)
        ]

        with self.assertRaisesRegex(ValueError, "minimum visible-frame fraction"):
            TaskPipeline._semantic_checkpoint_plan(references)

    def test_semantics_rejects_invented_marks_on_invisible_frame(self) -> None:
        base = np.full((100, 100, 3), 80, dtype=np.uint8)
        white = np.full((100, 100, 3), config.BACKGROUND_RGB, dtype=np.uint8)
        marked_reference = white.copy()
        marked_reference[40:50, 40:50] = [255, 0, 0]
        marked_target = base.copy()
        marked_target[40:50, 40:50] = [255, 0, 0]
        inputs = [base.copy() for _ in range(config.FRAMES_PER_WINDOW)]
        references = [white.copy() for _ in range(2)] + [
            marked_reference.copy() for _ in range(config.FRAMES_PER_WINDOW - 2)
        ]
        targets = [base.copy() for _ in range(2)] + [
            marked_target.copy() for _ in range(config.FRAMES_PER_WINDOW - 2)
        ]
        observed_references = [frame.copy() for frame in references]
        observed_references[0][30:50, 30:50] = [255, 0, 0]
        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary)
            (sample / "reference").mkdir()
            TaskPipeline._write_video(sample / "input_video.mp4", inputs)
            TaskPipeline._write_video(sample / config.REFERENCE_PATH, observed_references)
            TaskPipeline._write_video(sample / "target_video.mp4", targets)

            with self.assertRaisesRegex(ValueError, "invents EEF marks"):
                TaskPipeline._validate_semantics(sample, inputs, references, targets)

            observed_targets = [frame.copy() for frame in targets]
            observed_targets[0][30:50, 30:50] = [255, 0, 0]
            TaskPipeline._write_video(sample / config.REFERENCE_PATH, references)
            TaskPipeline._write_video(sample / "target_video.mp4", observed_targets)
            with self.assertRaisesRegex(ValueError, "invents EEF marks"):
                TaskPipeline._validate_semantics(sample, inputs, references, targets)

    def test_canonical_sample_ids_are_stable(self) -> None:
        self.assertEqual(
            TaskPipeline._sample_id(8),
            "Task_284_robot_EEF_action_visualization_000000008",
        )

    def test_frozen_roster_is_task284_and_immutable(self) -> None:
        sources = load_roster()
        self.assertEqual(len(sources), 3046)
        self.assertEqual(
            [source.lab for source in sources[:11]],
            [
                "AUTOLab", "CLVR", "GuptaLab", "ILIAD", "IPRL", "IRIS",
                "PennPAL", "RAIL", "REAL", "RPL", "TRI",
            ],
        )
        self.assertEqual(len({source.source_id for source in sources}), len(sources))
        self.assertTrue(sources[0].video.version_id)
        self.assertEqual(len(sources[0].video.sha256), 64)
        record = json.loads(config.DEFAULT_ROSTER_PATH.read_text(encoding="utf-8"))
        self.assertEqual(record["schema_version"], "tv2v-task284-source-roster/1")

    def test_publish_refuses_nonidentical_remote_object(self) -> None:
        class CollisionClient:
            put_called = False

            @staticmethod
            def head_object(**_kwargs):
                return {"ContentLength": 999, "Metadata": {"sha256": "0" * 64}}

            def put_object(self, **_kwargs):
                self.put_called = True

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample"
            self.make_payload_fixture(sample)
            client = CollisionClient()
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                publish_sample(sample, "s3://__OMNI_RV2V_BUCKET__/validation/task284", s3_client=client)
            self.assertFalse(client.put_called)

    def test_publish_preflights_all_keys_before_writing(self) -> None:
        class LateCollisionClient:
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
            client = LateCollisionClient()
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                publish_sample(sample, "s3://__OMNI_RV2V_BUCKET__/validation/task284", s3_client=client)
            self.assertEqual(client.put_calls, 0)

    def test_metadata_1_0_reference_fingerprint_contract(self) -> None:
        sample_id = f"{config.TASK_ID}_{config.TASK_NAME}_000000001"
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "rv2v"},
            "source": {"dataset": "DROID 1.0.1", "split": "success", "sample_id": "episode@rows-0-59", "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example.mp4"},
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
            "pipeline": {"name": config.TASK_NAME, "version": config.PIPELINE_VERSION, "commit": "a" * 40},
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

    def test_task_metadata_binds_complete_renderer_contract(self) -> None:
        pipeline = object.__new__(TaskPipeline)
        source = load_roster()[0]
        candidate = type("CandidateFixture", (), {
            "source": source,
            "row_indices": tuple(range(120, 180)),
            "visible_frame_fraction": 1.0,
            "minimum_visible_axes": 3,
            "minimum_projected_axis_length_px": 12.0,
            "mean_projected_axis_length_px": 18.0,
        })()
        reference_asset = {
            "path": config.REFERENCE_PATH,
            "mime_type": "video/mp4",
            "bytes": 123,
            "sha256": "b" * 64,
            "properties": {"width": 1280, "height": 720, "fps": 15.0, "num_frames": 60},
        }
        metadata = pipeline._metadata(
            TaskPipeline._sample_id(1), candidate, "a" * 40, reference_asset
        )
        self.assertEqual(metadata["task"]["modality"], "rv2v")
        self.assertEqual(metadata["reference"]["assets"], [reference_asset])
        renderer = metadata["optional"]["eef_visualization"]
        self.assertEqual(renderer["background_rgb"], list(config.BACKGROUND_RGB))
        self.assertEqual(renderer["origin_rgb"], list(config.ORIGIN_RGB))
        self.assertEqual(renderer["line_width_at_720p"], config.LINE_WIDTH_AT_720P)
        self.assertEqual(renderer["origin_radius_at_720p"], config.ORIGIN_RADIUS_AT_720P)
        self.assertEqual(
            renderer["minimum_visible_frame_fraction"],
            config.MIN_VISIBLE_FRAME_FRACTION,
        )
        self.assertEqual(
            metadata["optional"]["source_pair"]["video_bytes"],
            source.video.bytes,
        )


if __name__ == "__main__":
    unittest.main()
