from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config
from src.assets import AssetRecord, load_census
from src.generator import _failure_record, _resume_failure, _write_failure_create_only
from src.render import (
    GLTF_Y_UP_TO_Z_UP,
    assert_runtime_versions,
    camera_pose,
    deterministic_mesh_node_order,
)


class ConfigTests(unittest.TestCase):
    def test_prompt_is_exact_english_contract(self) -> None:
        self.assertEqual(
            config.PROMPT,
            "Continue moving the camera to show the bottom of the object and "
            "inverted views.",
        )

    def test_runtime_versions_are_exact(self) -> None:
        assert_runtime_versions()

    def test_population_is_complete_cc_by_census(self) -> None:
        self.assertEqual(config.EXPECTED_FULL_SAMPLES, 704_846)

    def test_render_configuration_disables_mesa_shader_cache(self) -> None:
        self.assertEqual(config.PIPELINE_VERSION, "0.3.1")
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            self.assertEqual(os.environ["MESA_SHADER_CACHE_DISABLE"], "true")
        self.assertEqual(
            config.canonical_render_configuration()["mesa_shader_cache"],
            "disabled",
        )
        self.assertEqual(config.RENDER_SEQUENCE_MAX_ATTEMPTS, 3)
        self.assertEqual(config.RENDER_SEQUENCE_REQUIRED_MATCHES, 2)
        self.assertEqual(
            config.canonical_render_configuration()[
                "render_attempt_process_isolation"
            ],
            "fresh-python-process",
        )

    def test_uid_hash_assigns_stable_trajectory(self) -> None:
        self.assertEqual(
            config.trajectory_variant_for_uid(
                "3fff5bbe42bf4ffeb95bbcddb5d39688"
            ),
            3,
        )
        self.assertEqual(
            config.trajectory_variant_for_uid(
                "d8f4db44224e488482aff53466e06fe6"
            ),
            1,
        )

    def test_input_centers_stay_above_equator(self) -> None:
        for variant in range(config.TRAJECTORY_VARIANTS):
            elevations = [
                config.frame_state(variant, frame)["elevation_radians"]
                for frame in range(config.INPUT_FRAMES)
            ]
            self.assertGreater(min(elevations), 0.0)

    def test_continuation_crosses_equator_and_inverts(self) -> None:
        for variant in range(config.TRAJECTORY_VARIANTS):
            first = config.frame_state(variant, config.INPUT_FRAMES - 1)
            last = config.frame_state(variant, config.TARGET_FRAMES - 1)
            self.assertGreater(first["elevation_radians"], 0.0)
            self.assertLessEqual(math.degrees(last["elevation_radians"]), -65.0)
            self.assertEqual(first["roll_radians"], 0.0)
            self.assertAlmostEqual(last["roll_radians"], math.pi)

    def test_camera_rotations_are_orthonormal(self) -> None:
        for variant in range(config.TRAJECTORY_VARIANTS):
            for frame in (0, 35, 36, 60, 83):
                pose = camera_pose(config.frame_state(variant, frame))
                rotation = pose[:3, :3]
                np.testing.assert_allclose(
                    rotation.T @ rotation, np.eye(3), atol=1e-9
                )
                self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=9)

    def test_gltf_y_up_bridge_is_right_handed(self) -> None:
        rotation = GLTF_Y_UP_TO_Z_UP[:3, :3]
        np.testing.assert_allclose(rotation @ [1, 0, 0], [1, 0, 0])
        np.testing.assert_allclose(rotation @ [0, 1, 0], [0, 0, 1])
        np.testing.assert_allclose(rotation @ [0, 0, 1], [0, -1, 0])
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_sample_ids_are_stable(self) -> None:
        self.assertEqual(
            config.sample_id(0),
            "Task_450_objaverse_upper_hemisphere_to_full_sphere_orbit_completion_"
            "000000000",
        )
        self.assertEqual(
            config.sample_id(704_845),
            "Task_450_objaverse_upper_hemisphere_to_full_sphere_orbit_completion_"
            "000704845",
        )
        with self.assertRaises(ValueError):
            config.sample_id(704_846)

    def test_equal_distance_mesh_nodes_use_name_tie_break(self) -> None:
        class Mesh:
            def __init__(self, transparent: bool) -> None:
                self.is_transparent = transparent

        class Node:
            def __init__(self, name: str, transparent: bool) -> None:
                self.name = name
                self.mesh = Mesh(transparent)

        class Scene:
            def __init__(self) -> None:
                self.main_camera_node = Node("camera", False)
                self.mesh_nodes = {
                    Node("asset-0002", False),
                    Node("asset-0000", False),
                    Node("asset-0003", True),
                    Node("asset-0001", True),
                }

            def get_pose(self, node: Node) -> np.ndarray:
                pose = np.eye(4)
                if node is not self.main_camera_node:
                    pose[0, 3] = 1.0
                return pose

        names = [node.name for node in deterministic_mesh_node_order(Scene())]
        self.assertEqual(
            names,
            ["asset-0000", "asset-0002", "asset-0001", "asset-0003"],
        )


class CensusTests(unittest.TestCase):
    def test_census_is_frozen_and_cc_by(self) -> None:
        census = load_census()
        self.assertEqual(census["dataset_revision"], config.DATASET_REVISION)
        self.assertEqual(census["record_count"], 704_846)
        self.assertEqual(census["license_field"], "license")
        self.assertEqual(census["license_value"], "by")
        self.assertEqual(len(census["metadata_shards"]), 160)

    def test_census_order_and_digest_are_stable(self) -> None:
        census = load_census()
        self.assertEqual(census["first_uid"], "00000054c36d44a2a483bdbff31d8edf")
        self.assertEqual(census["last_uid"], "zzFwcq9JoKnD2843JqZXuxXvAWC")
        self.assertEqual(
            census["uid_list_sha256_lf"],
            "b34a53e4c71a6bf737f5bded1f6899dd9ae463f9d7ffb5dbbf8c09eb40832fa3",
        )


class FailureLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = AssetRecord(
            uid="3641a0f251ca4852a2441c23fa3ebdd5",
            object_path="glbs/000-083/3641a0f251ca4852a2441c23fa3ebdd5.glb",
            name="test",
            author="test-author",
            author_profile="https://example.invalid/author",
            viewer_url="https://example.invalid/object",
        )
        self.commit = "a" * 40

    def test_failure_is_stable_and_does_not_capture_local_paths(self) -> None:
        failure = _failure_record(
            candidate_index=149233,
            record=self.record,
            commit=self.commit,
            exc=ValueError("frame 40 occupancy 0.006226 is invalid"),
        )
        self.assertEqual(failure["error_code"], "render_occupancy_out_of_bounds")
        self.assertEqual(
            failure["detail"],
            {"frame_index": 40, "observed_occupancy": 0.006226},
        )
        self.assertNotIn("error_message", failure)

    def test_failure_record_is_create_only_and_resumable(self) -> None:
        failure = _failure_record(
            candidate_index=149233,
            record=self.record,
            commit=self.commit,
            exc=ValueError("frame 40 occupancy 0.006226 is invalid"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_root = root / "samples"
            failure_root = root / "failures"
            self.assertEqual(
                _write_failure_create_only(failure_root, failure),
                "recorded-failure",
            )
            resumed = _resume_failure(
                failure_root=failure_root,
                output_root=output_root,
                candidate_index=149233,
                record=self.record,
                commit=self.commit,
            )
            self.assertEqual(resumed["status"], "resumed-known-failure")
            self.assertEqual(
                _write_failure_create_only(failure_root, failure),
                "resumed-known-failure",
            )


if __name__ == "__main__":
    unittest.main()
