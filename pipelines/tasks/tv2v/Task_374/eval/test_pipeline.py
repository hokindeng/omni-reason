from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from core.geometry_gate_a import (  # noqa: E402
    HEIGHT,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PALETTE,
    PROMPT as GEOMETRY_PROMPT,
    WIDTH,
    View,
    pose_matrix,
    project,
    render_target_frame,
    target_masks,
)
from src.pipeline.catalog import (  # noqa: E402
    GLOBAL_OFFSETS,
    PRIMARY_COUNTS,
    catalogs,
    load_census,
    select_candidates,
)
from src.pipeline.config import DEFAULT_CONFIG, PROMPT  # noqa: E402
from src.pipeline.sources import load_raw_manifest  # noqa: E402

class Task374ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.census = load_census(ROOT / "config" / "frozen-census.json")
        cls.primary, cls.reserves = catalogs(cls.census)

    def test_frozen_config(self) -> None:
        DEFAULT_CONFIG.validate()
        self.assertFalse(PROMPT.endswith("\n"))
        for required_text in (
            "green (RGB 64, 200, 64)",
            "red (RGB 220, 64, 64)",
            "blue (RGB 64, 160, 240)",
            "gray (RGB 96, 96, 96)",
            "dark gray (RGB 24, 24, 24)",
            "NO_PREDECESSOR",
        ):
            self.assertIn(required_text, PROMPT)
        self.assertEqual(GEOMETRY_PROMPT, PROMPT)
        self.assertEqual(DEFAULT_CONFIG.pipeline_version, "0.1.1")
        self.assertEqual((DEFAULT_CONFIG.width, DEFAULT_CONFIG.height), (640, 640))
        self.assertEqual((DEFAULT_CONFIG.output_width, DEFAULT_CONFIG.output_height), (1284, 674))
        self.assertEqual((DEFAULT_CONFIG.clip_frames, DEFAULT_CONFIG.fps), (40, 10.0))
        self.assertEqual(DEFAULT_CONFIG.decoded_palette_tolerance, 1)

    def test_release_census_and_primary_identity(self) -> None:
        self.assertEqual(len(self.primary), 10_000)
        self.assertEqual([candidate.candidate_index for candidate in self.primary], list(range(10_000)))
        self.assertEqual({split: len(rows) for split, rows in self.reserves.items()}, {"train": 1600, "val": 200, "test": 200})
        for split, offset in GLOBAL_OFFSETS.items():
            candidate = self.primary[offset]
            self.assertEqual(candidate.split, split)
            self.assertEqual(candidate.sample_id[-9:], f"{offset:09d}")
            self.assertEqual(len(candidate.frame_ids), 40)

    def test_selection_is_explicit_and_ordered(self) -> None:
        selected = select_candidates(
            self.primary, num_samples=None, candidate_indices=[0, 8000, 9000]
        )
        self.assertEqual([candidate.split for candidate in selected], ["train", "val", "test"])
        with self.assertRaisesRegex(ValueError, "unique and strictly increasing"):
            select_candidates(self.primary, num_samples=None, candidate_indices=[2, 1])

    def test_gate_b_selection_is_frozen_before_target_generation(self) -> None:
        selection = json.loads(
            (ROOT / "config" / "gate-b-selection.json").read_text(encoding="utf-8")
        )
        self.assertEqual(selection["status"], "FROZEN_BEFORE_FORMAL_GENERATION")
        self.assertFalse(selection["target_qc_used"])
        self.assertFalse(selection["engineering_demo_reused"])
        self.assertEqual(selection["selection_count"], 8)
        self.assertEqual(selection["split_counts"], {"train": 4, "val": 2, "test": 2})
        self.assertEqual(
            [row["candidate_index"] for row in selection["rows"]],
            [803, 1728, 2412, 6722, 8054, 8803, 9065, 9822],
        )
        self.assertEqual(
            len({row["environment"] for row in selection["rows"]}), 8
        )
        self.assertEqual(
            sum(row["pose_stratum"].startswith("low-") for row in selection["rows"]),
            4,
        )
        self.assertEqual(
            sum(row["pose_stratum"].startswith("high-") for row in selection["rows"]),
            4,
        )

    def test_gate_b_raw_plan_is_bounded_and_not_claimed_as_binding(self) -> None:
        plan = json.loads(
            (ROOT / "config" / "gate-b-raw-plan.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            plan["status"], "PRE_DOWNLOAD_HEAD_INVENTORY_NOT_CANONICAL_RAW_BINDING"
        )
        self.assertEqual(plan["source_trajectory_count"], 8)
        self.assertEqual(plan["object_count"], 24)
        self.assertEqual(plan["total_bytes"], 25_601_668_137)
        self.assertEqual(
            {row["modality"] for row in plan["objects"]},
            {"rgb", "depth", "metadata"},
        )

    def test_environment_and_trajectory_cross_split_leakage_zero(self) -> None:
        environment_split: dict[str, str] = {}
        trajectory_split: dict[str, str] = {}
        frame_keys: dict[str, set[tuple[str, int]]] = {name: set() for name in PRIMARY_COUNTS}
        for candidate in self.primary:
            environment = candidate.source_identity.split("/", 1)[0]
            self.assertIn(environment_split.setdefault(environment, candidate.split), (candidate.split,))
            self.assertIn(
                trajectory_split.setdefault(candidate.source_identity, candidate.split),
                (candidate.split,),
            )
            frame_keys[candidate.split].update(
                (candidate.source_identity, frame) for frame in candidate.frame_ids
            )
        self.assertFalse(frame_keys["train"] & frame_keys["val"])
        self.assertFalse(frame_keys["train"] & frame_keys["test"])
        self.assertFalse(frame_keys["val"] & frame_keys["test"])

    def test_ordered_same_split_reserve(self) -> None:
        primary = self.primary[0]
        reserve = self.reserves["train"][0]
        inventory = {row["identity"]: row for row in self.census["archive_inventory"]}
        replacement = primary.with_replacement(reserve, inventory[reserve["identity"]], 0)
        self.assertEqual(replacement.sample_id, primary.sample_id)
        self.assertEqual(replacement.split, primary.split)
        self.assertTrue(replacement.replacement_used)
        self.assertNotEqual(replacement.source_identity, primary.source_identity)

    def test_identity_transform_is_stable_and_partitioned(self) -> None:
        depth = np.full((HEIGHT, WIDTH), 10.0, dtype=np.float64)
        transform = np.eye(4, dtype=np.float64)
        view = View(depth=depth, pose_world_from_camera=transform)
        projection = project(view, view)
        self.assertTrue(np.all(projection["source_valid"]))
        self.assertTrue(np.all(projection["stable"]))
        self.assertLessEqual(float(np.max(projection["round_trip_error"])), 1e-10)
        source, destination, metrics = target_masks(view, view)
        self.assertTrue(np.all(source == "STABLE_VISIBLE"))
        self.assertTrue(np.all(destination == "STABLE_VISIBLE"))
        self.assertAlmostEqual(
            metrics["source_stable_fraction_of_valid"]
            + metrics["source_occluded_or_out_fraction_of_valid"],
            1.0,
        )
        self.assertAlmostEqual(
            metrics["destination_stable_fraction_of_valid"]
            + metrics["destination_newly_visible_fraction_of_valid"],
            1.0,
        )

    def test_invalid_depth_is_isolated(self) -> None:
        depth = np.full((HEIGHT, WIDTH), 10.0, dtype=np.float64)
        depth[0, :4] = (np.nan, np.inf, 0.09, 100.01)
        view = View(depth=depth, pose_world_from_camera=np.eye(4))
        source, destination, _metrics = target_masks(view, view)
        self.assertTrue(np.all(source[0, :4] == "INVALID_DEPTH"))
        self.assertTrue(np.all(destination[0, :4] == "INVALID_DEPTH"))
        self.assertFalse(np.any(source[0, :4] == "OCCLUDED_OR_OUT_OF_VIEW"))
        self.assertFalse(np.any(destination[0, :4] == "NEWLY_VISIBLE"))

    def test_pose_conversion_and_frame_zero(self) -> None:
        pose = np.asarray([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
        transform = pose_matrix(pose)
        np.testing.assert_array_equal(transform[:3, 3], pose[:3])
        frame = render_target_frame(None, None)
        self.assertEqual(frame.shape, (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3))
        self.assertTrue(np.all(frame[33:673, 1:641] == PALETTE["NO_PREDECESSOR"]))
        self.assertTrue(np.all(frame[33:673, 643:1283] == PALETTE["NO_PREDECESSOR"]))

    def test_metadata_fingerprint_ignores_pipeline_commit(self) -> None:
        metadata = {
            "schema_version": "1.2",
            "sample_id": self.primary[0].sample_id,
            "task": {"id": "Task_374", "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
            "source": {
                "dataset": "TartanGround",
                "split": "train",
                "sample_id": "source",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/source#frames=000000..000039",
            },
            "media": {
                "input": {"file": "input_video.mp4", "width": 640, "height": 640, "fps": 10.0, "num_frames": 40},
                "target": {"file": "target_video.mp4", "width": 1284, "height": 674, "fps": 10.0, "num_frames": 40},
            },
            "pipeline": {
                "name": DEFAULT_CONFIG.pipeline_name,
                "version": DEFAULT_CONFIG.pipeline_version,
                "commit": "a" * 40,
            },
            "optional": {"candidate_index": 0},
            "identity": {"sample_fingerprint": "0" * 64},
        }
        fingerprint = compute_sample_fingerprint(metadata)
        metadata["identity"]["sample_fingerprint"] = fingerprint
        validate_metadata(metadata, expected_commit="a" * 40, require_1_2=True)
        metadata["pipeline"]["commit"] = "b" * 40
        self.assertEqual(compute_sample_fingerprint(metadata), fingerprint)

    def test_formal_raw_manifest_requires_immutable_fields(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "raw.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": "task374-raw-manifest/1",
                        "objects": [
                            {
                                "source_identity": "House/Data_omni/P0002",
                                "modality": "rgb",
                                "uri": "s3://bucket/key",
                                "version_id": "version",
                                "etag": "etag",
                                "sha256": "a" * 64,
                                "bytes": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            observed = load_raw_manifest(path)
            self.assertIn("House/Data_omni/P0002::rgb", observed)


if __name__ == "__main__":
    unittest.main()
