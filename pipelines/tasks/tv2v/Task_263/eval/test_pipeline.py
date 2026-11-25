"""Synthetic geometry, selection, four-file, and resume tests for Task_263."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_metadata
from src.pipeline.config import (
    FPS,
    InventoryIdentity,
    MIN_MAXIMUM_VISIBLE_EDGE_RATIO,
    MIN_RECOGNIZABLE_FRAMES,
    MIN_SEGMENT_FRAMES,
    MIN_VISIBLE_FRAME_FRACTION,
    MIN_VISIBLE_FRAMES,
    SEGMENT_FRAME_LIMIT,
)
from src.pipeline.geometry import (
    camera_corners,
    cuboid_corners,
    depth_visible_segments,
    projected_box_recognizability,
)
from src.pipeline.media import validate_sample
from src.pipeline.pipeline import ObjectObservation, Task263Pipeline, prompt_for


def annotation(uid: str, label: str, object_id: int, centroid: list[float]) -> dict:
    return {
        "uid": uid,
        "label": label,
        "objectId": object_id,
        "segments": {
            "obbAligned": {
                "axesLengths": [0.8, 0.8, 0.8],
                "centroid": centroid,
                "normalizedAxes": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            },
            "segments": [object_id],
        },
    }


class GeometryTest(unittest.TestCase):
    def test_depth_hides_box_behind_observed_surface(self) -> None:
        box = cuboid_corners(annotation("uid", "sofa", 1, [0.0, 0.0, 2.0]))
        corners = camera_corners(box, np.eye(4))
        intrinsics = np.asarray(((40, 0, 32), (0, 40, 24), (0, 0, 1)), dtype=float)
        segments, ratio, visible = depth_visible_segments(
            corners,
            intrinsics,
            np.full((48, 64), 1.0, dtype=float),
            near=0.05,
            absolute_tolerance=0.15,
            relative_tolerance=0.05,
            min_visible_ratio=0.10,
            min_visible_samples=20,
        )
        self.assertEqual(segments, [])
        self.assertEqual(visible, 0)
        self.assertEqual(ratio, 0.0)

    def test_prompt_names_one_visible_instance(self) -> None:
        prompt = prompt_for(
            "the television monitor that is the only visible television monitor in this clip"
        )
        self.assertIn("only visible television monitor", prompt)
        self.assertNotIn("region", prompt)
        self.assertIn("everything else unchanged", prompt)

    def test_recognizability_rejects_a_tiny_cropped_sliver(self) -> None:
        intrinsics = np.asarray(((60, 0, 48), (0, 60, 36), (0, 0, 1)), dtype=float)
        clear = camera_corners(
            cuboid_corners(annotation("clear", "refrigerator", 1, [0.0, 0.0, 2.0])),
            np.eye(4),
        )
        recognizable, in_frame_ratio, area_fraction = projected_box_recognizability(
            clear,
            intrinsics,
            96,
            72,
            near=0.05,
            minimum_in_frame_ratio=0.70,
            minimum_area_fraction=0.02,
        )
        self.assertTrue(recognizable)
        self.assertEqual(in_frame_ratio, 1.0)
        self.assertGreater(area_fraction, 0.02)

        sliver = camera_corners(
            cuboid_corners(annotation("sliver", "refrigerator", 1, [3.2, 0.0, 2.0])),
            np.eye(4),
        )
        recognizable, in_frame_ratio, _ = projected_box_recognizability(
            sliver,
            intrinsics,
            96,
            72,
            near=0.05,
            minimum_in_frame_ratio=0.70,
            minimum_area_fraction=0.02,
        )
        self.assertFalse(recognizable)
        self.assertLess(in_frame_ratio, 0.70)


class PipelineTest(unittest.TestCase):
    def _fixture(
        self,
        root: Path,
        *,
        objects: list[dict] | None = None,
        frame_count: int = SEGMENT_FRAME_LIMIT,
    ) -> tuple[Path, Path]:
        archives = root / "archives"
        archive_path = archives / "Training" / "00000001.zip"
        archive_path.parent.mkdir(parents=True)
        source = root / "fixture"
        frames = source / "00000001_frames"
        rgb_dir = frames / "lowres_wide"
        depth_dir = frames / "lowres_depth"
        intrinsics_dir = frames / "lowres_wide_intrinsics"
        rgb_dir.mkdir(parents=True)
        depth_dir.mkdir()
        intrinsics_dir.mkdir()
        timestamps = [f"{index * 0.1:.3f}" for index in range(frame_count)]
        for index, timestamp in enumerate(timestamps):
            image = np.full((72, 96, 3), 70 + index, dtype=np.uint8)
            cv2.rectangle(image, (38, 26), (58, 47), (120, 95, 75), -1)
            cv2.imwrite(str(rgb_dir / f"00000001_{timestamp}.png"), image)
            cv2.imwrite(
                str(depth_dir / f"00000001_{timestamp}.png"),
                np.full((72, 96), 2000, dtype=np.uint16),
            )
            (intrinsics_dir / f"00000001_{timestamp}.pincam").write_text(
                "96 72 60 60 48 36\n", encoding="utf-8"
            )
        (frames / "lowres_wide.traj").write_text(
            "".join(f"{timestamp} 0 0 0 0 0 0\n" for timestamp in timestamps),
            encoding="utf-8",
        )
        if objects is None:
            objects = [
                annotation("bed-uid", "bed", 1, [0.0, 0.0, 2.0]),
                annotation("tv-left", "tv_monitor", 2, [0.0, 0.0, 2.0]),
                annotation("tv-right", "tv_monitor", 3, [0.0, 0.0, 2.0]),
            ]
        (source / "00000001_3dod_annotation.json").write_text(
            json.dumps({"data": objects}), encoding="utf-8"
        )
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(source))
        selected = [
            {
                "video_id": f"{index + 1:08d}",
                "visit_id": f"visit-{index + 1:08d}",
                "fold": "Training",
                "content_length": archive_path.stat().st_size if index == 0 else 1,
                "etag": f"etag-{index}",
            }
            for index in range(1000)
        ]
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps({"requested_count": 1000, "selected": selected}),
            encoding="utf-8",
        )
        return manifest, archives

    @staticmethod
    def _write_generation_inventory(
        path: Path,
        pipeline: Task263Pipeline,
        entries: list[dict],
        *,
        source_inventory_digest: str = "b" * 64,
    ) -> InventoryIdentity:
        policy = pipeline._inventory_policy()
        payload = {
            "schema_version": "task263-eligibility-inventory/2",
            "task": {
                "id": "Task_263",
                "name": "prompt_guided_single_object_3d_grounding",
            },
            "source_manifest_uri": (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_145_indoor_3d_object_box_visualization_data-pipeline/"
                "audit/selected_1000_manifest.json"
            ),
            "source_capture_count": 1,
            "policy": policy,
            "policy_digest": pipeline._canonical_digest(policy),
            "source_inventory_digest": source_inventory_digest,
            "shard_digests": [],
            "counts": {"eligible_candidates": len(entries)},
            "eligible_candidates": entries,
        }
        payload["inventory_digest"] = pipeline._canonical_digest(payload)
        path.write_text(json.dumps(payload), encoding="utf-8")
        identity = InventoryIdentity(
            source_manifest_sha256=hashlib.sha256(
                pipeline.candidate_manifest.read_bytes()
            ).hexdigest(),
            source_inventory_digest=source_inventory_digest,
            continuous_inventory_digest=payload["inventory_digest"],
            source_capture_count=1,
            eligible_candidate_count=len(entries),
        )
        pipeline.inventory_identity = identity
        return identity

    def test_four_file_unique_label_selection_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root)
            output = root / "output"
            commit = "a" * 40
            inventory = root / "inventory.json"
            pipeline = Task263Pipeline(
                manifest, archives, output, commit=commit, inventory=inventory
            )
            self._write_generation_inventory(
                inventory,
                pipeline,
                [
                    {
                        "dataset_index": 0,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000000"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "bed-uid",
                    }
                ],
            )
            first = pipeline.run(num_samples=1)
            self.assertEqual(first["processed"], 1)
            self.assertEqual(first["selected"], 1)
            self.assertEqual(first["excluded_ambiguous_label"], 2)
            sample_id = "Task_263_prompt_guided_single_object_3d_grounding_000000000"
            sample = output / sample_id
            validate_sample(sample, commit)
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
            self.assertEqual(metadata["optional"]["selected_object"]["uid"], "bed-uid")
            self.assertEqual(metadata["optional"]["same_label_visible_instance_count"], 1)
            self.assertEqual(
                metadata["optional"]["visible_frame_count"], SEGMENT_FRAME_LIMIT
            )
            self.assertEqual(
                metadata["optional"]["recognizable_frame_count"], SEGMENT_FRAME_LIMIT
            )
            self.assertEqual(metadata["media"]["input"]["fps"], FPS)
            self.assertIn("only visible bed", (sample / "prompt.txt").read_text())
            self.assertNotIn("region", (sample / "prompt.txt").read_text())
            second = pipeline.run(num_samples=1)
            self.assertEqual(second["processed"], 0)
            self.assertEqual(second["skipped"], 1)
            input_video = cv2.VideoCapture(str(sample / "input_video.mp4"))
            target_video = cv2.VideoCapture(str(sample / "target_video.mp4"))
            ok_input, input_frame = input_video.read()
            ok_target, target_frame = target_video.read()
            input_video.release()
            target_video.release()
            self.assertTrue(ok_input and ok_target)
            self.assertGreater(
                np.abs(input_frame.astype(int) - target_frame.astype(int)).sum(), 0
            )

    def test_ambiguous_same_label_selector_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root)
            pipeline = Task263Pipeline(
                manifest,
                archives,
                root / "output",
                commit="b" * 40,
                inventory=root / "inventory.json",
            )
            self._write_generation_inventory(
                root / "inventory.json",
                pipeline,
                [
                    {
                        "dataset_index": 0,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000000"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "bed-uid",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "not eligible"):
                pipeline.run(source_objects=[("00000001", 0, "tv-left")])

    def test_disjoint_selector_workers_use_global_inventory_ids(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-shards-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(
                root,
                objects=[
                    annotation("bed-uid", "bed", 1, [0.0, 0.0, 2.0]),
                    annotation("fireplace-uid", "fireplace", 2, [0.4, 0.0, 2.0]),
                ],
            )
            inventory = root / "inventory.json"
            output = root / "output"
            pipeline = Task263Pipeline(
                manifest,
                archives,
                output,
                commit="c" * 40,
                inventory=inventory,
            )
            self._write_generation_inventory(
                inventory,
                pipeline,
                [
                    {
                        "dataset_index": 0,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000000"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "bed-uid",
                    },
                    {
                        "dataset_index": 1,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000001"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "fireplace-uid",
                    },
                ],
            )
            first = pipeline.run(source_objects=[("00000001", 0, "fireplace-uid")])
            second = pipeline.run(source_objects=[("00000001", 0, "bed-uid")])
            self.assertEqual(first["processed"], 1)
            self.assertEqual(second["processed"], 1)
            self.assertEqual(
                sorted(item.name for item in output.iterdir()),
                [
                    "Task_263_prompt_guided_single_object_3d_grounding_000000000",
                    "Task_263_prompt_guided_single_object_3d_grounding_000000001",
                ],
            )
            resumed = pipeline.run(
                source_objects=[
                    ("00000001", 0, "bed-uid"),
                    ("00000001", 0, "fireplace-uid"),
                ]
            )
            self.assertEqual(resumed["processed"], 0)
            self.assertEqual(resumed["skipped"], 2)

    def test_partial_and_reordered_inventories_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-inventory-pin-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root)
            inventory = root / "inventory.json"
            pipeline = Task263Pipeline(
                manifest,
                archives,
                root / "output",
                commit="1" * 40,
                inventory=inventory,
            )
            entries = [
                {
                    "dataset_index": index,
                    "sample_id": (
                        "Task_263_prompt_guided_single_object_3d_grounding_"
                        f"{index:09d}"
                    ),
                    "video_id": "00000001",
                    "segment_index": 0,
                    "uid": uid,
                }
                for index, uid in enumerate(("bed-uid", "other-uid"))
            ]
            official = self._write_generation_inventory(inventory, pipeline, entries)
            baseline = json.loads(inventory.read_text(encoding="utf-8"))

            partial = dict(baseline)
            partial["eligible_candidates"] = partial["eligible_candidates"][:1]
            partial["counts"] = {"eligible_candidates": 1}
            partial.pop("inventory_digest")
            partial["inventory_digest"] = pipeline._canonical_digest(partial)
            inventory.write_text(json.dumps(partial), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "official continuous census"):
                pipeline._generation_inventory()

            reordered = dict(baseline)
            reordered["eligible_candidates"] = list(
                reversed(reordered["eligible_candidates"])
            )
            for index, item in enumerate(reordered["eligible_candidates"]):
                item["dataset_index"] = index
                item["sample_id"] = (
                    "Task_263_prompt_guided_single_object_3d_grounding_"
                    f"{index:09d}"
                )
            reordered.pop("inventory_digest")
            reordered["inventory_digest"] = pipeline._canonical_digest(reordered)
            inventory.write_text(json.dumps(reordered), encoding="utf-8")
            pipeline.inventory_identity = official
            with self.assertRaisesRegex(ValueError, "official continuous census"):
                pipeline._generation_inventory()

            inventory.write_text(json.dumps(baseline), encoding="utf-8")
            manifest.write_text(
                manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "official manifest"):
                pipeline._generation_inventory()

    def test_divergent_inventory_worker_collision_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-collision-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(
                root,
                objects=[
                    annotation("bed-uid", "bed", 1, [0.0, 0.0, 2.0]),
                    annotation("fireplace-uid", "fireplace", 2, [0.4, 0.0, 2.0]),
                ],
            )
            output = root / "output"
            inventory_a = root / "inventory-a.json"
            worker_a = Task263Pipeline(
                manifest,
                archives,
                output,
                commit="2" * 40,
                inventory=inventory_a,
            )
            self._write_generation_inventory(
                inventory_a,
                worker_a,
                [
                    {
                        "dataset_index": 0,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000000"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "bed-uid",
                    }
                ],
            )
            self.assertEqual(worker_a.run()["processed"], 1)

            inventory_b = root / "inventory-b.json"
            worker_b = Task263Pipeline(
                manifest,
                archives,
                output,
                commit="2" * 40,
                inventory=inventory_b,
            )
            self._write_generation_inventory(
                inventory_b,
                worker_b,
                [
                    {
                        "dataset_index": 0,
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000000"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "fireplace-uid",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "source identity differs"):
                worker_b.run()

    def test_inventory_is_resumable_and_does_not_encode_videos(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root)
            pipeline = Task263Pipeline(
                manifest, archives, root / "unused", commit="d" * 40
            )
            inventory_root = root / "inventory"
            first = pipeline.build_inventory(inventory_root, num_sources=1)
            second = pipeline.build_inventory(inventory_root, num_sources=1)
            self.assertEqual(first, second)
            self.assertEqual(first["counts"]["captures"], 1)
            self.assertEqual(first["counts"]["segments"], 1)
            self.assertEqual(first["counts"]["eligible_candidates"], 1)
            self.assertEqual(
                first["eligible_candidates"][0]["uid"], "bed-uid"
            )
            self.assertEqual(first["eligible_candidates"][0]["dataset_index"], 0)
            self.assertEqual(
                first["eligible_candidates"][0]["sample_id"],
                "Task_263_prompt_guided_single_object_3d_grounding_000000000",
            )
            self.assertFalse(any(inventory_root.rglob("*.mp4")))
            self.assertTrue((inventory_root / "inventory.json").is_file())
            source_path = inventory_root / "source_inventory.json"
            self.assertTrue(source_path.is_file())
            source = json.loads(source_path.read_text(encoding="utf-8"))
            source_digest = source.pop("inventory_digest")
            self.assertEqual(source_digest, pipeline._canonical_digest(source))
            self.assertEqual(first["source_inventory_digest"], source_digest)

            pipeline.inventory = inventory_root / "inventory.json"
            pipeline.inventory_identity = InventoryIdentity(
                source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                source_inventory_digest=source_digest,
                continuous_inventory_digest=first["inventory_digest"],
                source_capture_count=1,
                eligible_candidate_count=1,
            )
            self.assertEqual(len(pipeline._generation_inventory()), 1)

    def test_publisher_skipped_empty_annotation_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root, objects=[])
            pipeline = Task263Pipeline(
                manifest, archives, root / "unused", commit="e" * 40
            )
            inventory = pipeline.build_inventory(
                root / "inventory", num_sources=1
            )
            self.assertEqual(inventory["counts"]["captures"], 1)
            self.assertEqual(inventory["counts"]["segments"], 1)
            self.assertEqual(inventory["counts"]["annotated_objects"], 0)
            self.assertEqual(
                inventory["counts"]["excluded_no_3dod_objects"], 1
            )
            self.assertEqual(
                inventory["counts"]["excluded_captures_no_3dod_objects"], 1
            )
            self.assertEqual(inventory["counts"]["eligible_candidates"], 0)

    def test_reindex_rejects_nonofficial_self_consistent_source_inventory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-reindex-") as temporary_name:
            root = Path(temporary_name)
            policy = Task263Pipeline._inventory_policy()
            legacy_policy = dict(policy)
            legacy_policy.pop("eligibility_policy_version")
            legacy_policy["pipeline_version"] = "1.1.0"
            legacy = {
                "schema_version": "task263-eligibility-inventory/1",
                "task": {
                    "id": "Task_263",
                    "name": "prompt_guided_single_object_3d_grounding",
                },
                "source_manifest_uri": (
                    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                    "Task_145_indoor_3d_object_box_visualization_data-pipeline/"
                    "audit/selected_1000_manifest.json"
                ),
                "source_capture_count": 1000,
                "policy": legacy_policy,
                "policy_digest": Task263Pipeline._canonical_digest(legacy_policy),
                "shard_digests": ["a" * 64],
                "counts": {"eligible_candidates": 2},
                "eligible_candidates": [
                    {
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_000000001"
                        ),
                        "video_id": "00000001",
                        "segment_index": 0,
                        "uid": "first",
                    },
                    {
                        "sample_id": (
                            "Task_263_prompt_guided_single_object_3d_grounding_999001502"
                        ),
                        "video_id": "99999999",
                        "segment_index": 15,
                        "uid": "last",
                    },
                ],
            }
            legacy["inventory_digest"] = Task263Pipeline._canonical_digest(legacy)
            source = root / "legacy.json"
            destination = root / "continuous.json"
            source.write_text(json.dumps(legacy), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "reindex_inventory.py"),
                    "--input",
                    str(source),
                    "--output",
                    str(destination),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("approved official v1.1.0 census", result.stderr)
            self.assertFalse(destination.exists())

    def test_clear_object_thresholds_fail_closed(self) -> None:
        def observed(
            *,
            visible_frames: int,
            ratio: float,
            label: str = "bed",
            annotation_index: int = 0,
            recognizable_frames: int = MIN_RECOGNIZABLE_FRAMES,
        ) -> ObjectObservation:
            return ObjectObservation(
                annotation_index=annotation_index,
                annotation=annotation("uid", label, 1, [0.0, 0.0, 2.0]),
                box=np.zeros((8, 3), dtype=float),
                segments_by_frame=tuple(() for _ in range(SEGMENT_FRAME_LIMIT)),
                visible_frame_indices=tuple(range(visible_frames)),
                recognizable_frame_indices=tuple(range(recognizable_frames)),
                first_visible_region="center",
                first_visible_region_basis="projected-3d-box-center",
                center_regions_by_frame=tuple("center" for _ in range(SEGMENT_FRAME_LIMIT)),
                camera_distances_by_frame=tuple(2.0 for _ in range(SEGMENT_FRAME_LIMIT)),
                maximum_visible_edge_ratio=ratio,
                maximum_projected_box_in_frame_ratio=1.0,
                maximum_projected_box_area_fraction=0.10,
                visible_edge_sample_count=100,
            )

        too_short, counts = Task263Pipeline._eligibility(
            [observed(visible_frames=24, ratio=1.0)], SEGMENT_FRAME_LIMIT
        )
        self.assertEqual(too_short, [])
        self.assertEqual(counts["excluded_low_visibility"], 1)
        incomplete, counts = Task263Pipeline._eligibility(
            [observed(visible_frames=30, ratio=MIN_MAXIMUM_VISIBLE_EDGE_RATIO - 0.01)],
            SEGMENT_FRAME_LIMIT,
        )
        self.assertEqual(incomplete, [])
        self.assertEqual(counts["excluded_incomplete_box"], 1)
        accepted, counts = Task263Pipeline._eligibility(
            [observed(visible_frames=30, ratio=MIN_MAXIMUM_VISIBLE_EDGE_RATIO)],
            SEGMENT_FRAME_LIMIT,
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(counts, {})
        self.assertEqual(MIN_VISIBLE_FRAME_FRACTION, 0.30)

        unrecognizable, counts = Task263Pipeline._eligibility(
            [
                observed(
                    visible_frames=30,
                    ratio=1.0,
                    recognizable_frames=MIN_RECOGNIZABLE_FRAMES - 1,
                )
            ],
            SEGMENT_FRAME_LIMIT,
        )
        self.assertEqual(unrecognizable, [])
        self.assertEqual(counts["excluded_unrecognizable_object"], 1)

        brief_distractor = observed(visible_frames=1, ratio=1.0, annotation_index=1)
        rejected, counts = Task263Pipeline._eligibility(
            [observed(visible_frames=30, ratio=1.0), brief_distractor],
            SEGMENT_FRAME_LIMIT,
        )
        self.assertEqual(rejected, [])
        self.assertEqual(counts["excluded_ambiguous_label"], 1)
        self.assertEqual(counts["excluded_low_visibility"], 1)

    def test_tail_shorter_than_60_is_discarded(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(
                root, frame_count=MIN_SEGMENT_FRAMES - 1
            )
            pipeline = Task263Pipeline(
                manifest, archives, root / "unused", commit="f" * 40
            )
            inventory = pipeline.build_inventory(
                root / "inventory", num_sources=1
            )
            self.assertEqual(inventory["counts"]["segments"], 0)
            self.assertEqual(inventory["counts"]["excluded_short_tail_segments"], 1)
            self.assertEqual(
                inventory["counts"]["excluded_short_tail_frames"],
                MIN_SEGMENT_FRAMES - 1,
            )
            self.assertEqual(
                inventory["counts"]["excluded_captures_no_retained_segments"], 1
            )
            self.assertEqual(inventory["counts"]["eligible_candidates"], 0)

    def test_tail_of_exactly_60_is_retained(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task263-test-") as temporary_name:
            root = Path(temporary_name)
            manifest, archives = self._fixture(root, frame_count=MIN_SEGMENT_FRAMES)
            pipeline = Task263Pipeline(
                manifest, archives, root / "unused", commit="0" * 40
            )
            inventory = pipeline.build_inventory(root / "inventory", num_sources=1)
            self.assertEqual(inventory["counts"]["segments"], 1)
            self.assertEqual(inventory["counts"]["eligible_candidates"], 1)
            self.assertEqual(
                inventory["eligible_candidates"][0]["segment_frame_count"],
                MIN_SEGMENT_FRAMES,
            )


if __name__ == "__main__":
    unittest.main()
