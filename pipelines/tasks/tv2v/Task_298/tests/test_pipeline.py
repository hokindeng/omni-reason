from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.annotations import (  # noqa: E402
    DIRECTION_COORDINATE_CONVENTION,
    PROMPT_POLICY,
    SCHEMA_VERSION,
    load_annotations,
    seal_manifest,
    seal_record,
    validate_record,
)
from src.pipeline.config import PIPELINE_VERSION  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    load_candidate_inventory,
    seal_inventory,
)
from src.pipeline.models import MediaProbe  # noqa: E402
from src.pipeline.prompting import build_prompt, normalize_source_task  # noqa: E402
from src.pipeline.source import sample_id  # noqa: E402
from src.pipeline.timing import derive_split, detect_motion_onset  # noqa: E402
from src.pipeline.video import split_video  # noqa: E402


COMMIT = "a" * 40


def load_script_module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"task298_{name}_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load script module: {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PromptTest(unittest.TestCase):
    def step(self) -> dict:
        return {
            "verb": "move",
            "moving_entity": "yellow ceramic cup",
            "source_location": "left side of the table",
            "destination_location": "inside the white bowl",
            "direction": "rightward",
            "repetitions": 2,
        }

    def test_prompt_explicitly_binds_directions_to_current_camera_image(self) -> None:
        prompt = build_prompt([self.step()])
        self.assertEqual(
            prompt,
            "Complete the robot task. Use the current camera image as the coordinate "
            "system: left and right are the left and right sides of this image, and up "
            "and down are its top and bottom. Move the yellow ceramic cup "
            "from left side of the table to inside the white bowl, moving "
            "toward the right side of the current camera image twice.",
        )
        self.assertNotIn("moving rightward", prompt.lower())

    def test_prompt_rejects_vague_language(self) -> None:
        step = self.step()
        step["moving_entity"] = "some object"
        with self.assertRaisesRegex(ValueError, "vague"):
            build_prompt([step])

    def test_prompt_omits_ambiguous_direction_but_keeps_exact_count(self) -> None:
        step = self.step()
        step["direction"] = None
        self.assertEqual(
            build_prompt([step]),
            "Complete the robot task. Use the current camera image as the coordinate "
            "system: left and right are the left and right sides of this image, and up "
            "and down are its top and bottom. Move the yellow ceramic cup "
            "from left side of the table to inside the white bowl twice.",
        )

    def test_prompt_rejects_unmapped_direction(self) -> None:
        step = self.step()
        step["direction"] = "forward"
        with self.assertRaisesRegex(ValueError, "direction_invalid"):
            build_prompt([step])

    def test_empty_prompt_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty_source_task"):
            normalize_source_task("  \n ")


class AnnotationTest(unittest.TestCase):
    def record(self) -> dict:
        return seal_record({
            "source_uuid": "lab+episode",
            "camera_role": "ext1",
            "video_version_id": "version-1",
            "action_steps": [PromptTest().step()],
            "quality": {
                "robot_arm_visibility": "most",
                "robot_arm_visible_action_fraction": 0.82,
                "person_or_body_part_visible": False,
                "unrelated_nonrobot_motion_detected": False,
                "camera_motion_detected": False,
                "task_relevant_moving_entities": ["yellow ceramic cup"],
            },
            "video_frame_count": 24,
            "frame_evidence": list(range(24)),
        })

    def test_annotation_record_accepts_specific_visible_action(self) -> None:
        self.assertEqual(validate_record(self.record())["camera_role"], "ext1")

    def test_annotation_rejects_independent_motion(self) -> None:
        record = self.record()
        record["quality"]["unrelated_nonrobot_motion_detected"] = True
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "unrelated_nonrobot_motion"):
            validate_record(record)

    def test_annotation_rejects_visible_person_or_hand(self) -> None:
        record = self.record()
        record["quality"]["person_or_body_part_visible"] = True
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "person_or_body_part_visible"):
            validate_record(record)

    def test_annotation_rejects_robot_actuator_as_task_entity(self) -> None:
        record = self.record()
        record["action_steps"][0]["moving_entity"] = "robot hand"
        record["quality"]["task_relevant_moving_entities"] = ["robot hand"]
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "moving_entity_is_robot_actuator"):
            validate_record(record)

    def test_annotation_rejects_robot_as_location(self) -> None:
        record = self.record()
        record["action_steps"][0]["destination_location"] = "held by the robot"
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "destination_location_not_physical"):
            validate_record(record)

    def test_annotation_rejects_partial_arm_view(self) -> None:
        record = self.record()
        record["quality"]["robot_arm_visibility"] = "partial"
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "robot_arm_not_sufficiently_visible"):
            validate_record(record)

    def test_annotation_rejects_monocular_depth_direction(self) -> None:
        record = self.record()
        record["action_steps"][0]["direction"] = "forward"
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "direction_invalid"):
            validate_record(record)

    def test_annotation_rejects_sparse_inspection(self) -> None:
        record = self.record()
        record["video_frame_count"] = 240
        record["frame_evidence"] = list(range(0, 240, 10))
        record = seal_record(record)
        with self.assertRaisesRegex(ValueError, "incomplete_span"):
            validate_record(record)

    def test_annotation_manifest_binds_model_sampling_and_agent_review(self) -> None:
        manifest = seal_manifest({
            "schema_version": SCHEMA_VERSION,
            "task": {
                "id": "Task_298",
                "name": "droid_language_conditioned_robot_task_completion",
            },
            "annotation_policy": {
                "prompt_policy": PROMPT_POLICY,
                "direction_coordinate_convention": DIRECTION_COORDINATE_CONVENTION,
                "model_id": "Qwen/Qwen2.5-VL-32B-Instruct-AWQ",
                "model_revision": "a" * 40,
                "sampling_policy": "32_even_full_span_frames_plus_edge_crops",
                "inference_prompt_sha256": "b" * 64,
                "review_policy": "owner_agent_dense_visual_review/v1",
                "reviewer_role": "owner_agent",
            },
            "records": [self.record()],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            loaded = load_annotations(path)
        self.assertIn(("lab+episode", "ext1"), loaded)

    def test_gate_b_owner_reviewed_manifest_is_sealed_and_specific(self) -> None:
        loaded = load_annotations(
            ROOT / "annotations" / "gate-b-owner-reviewed-v6.json"
        )
        self.assertEqual(len(loaded), 12)
        for annotation in loaded.values():
            prompt = build_prompt(annotation["action_steps"])
            self.assertIn(
                "left and right are the left and right sides of this image", prompt
            )
            self.assertNotRegex(prompt.lower(), r"moving (?:left|right|up|down)ward")
            self.assertNotRegex(prompt.lower(), r"\b(?:etc|object|something)\b")

    def test_gate_b_camera_specific_rework_prompts(self) -> None:
        loaded = load_annotations(
            ROOT / "annotations" / "gate-b-owner-reviewed-v6.json"
        )
        clvr_uuid = "CLVR+236539bc+2023-05-09-01h-31m-33s"
        ext1_prompt = build_prompt(loaded[(clvr_uuid, "ext1")]["action_steps"])
        ext2_prompt = build_prompt(loaded[(clvr_uuid, "ext2")]["action_steps"])
        self.assertNotEqual(ext1_prompt, ext2_prompt)
        self.assertIn("center-right area", ext1_prompt)
        self.assertIn("near center", ext2_prompt)
        self.assertNotIn("far-right", ext1_prompt)
        self.assertNotIn("far-right", ext2_prompt)

        rad_ext2 = build_prompt(
            loaded[("RAD+c6cf6b42+2023-08-31-14h-00m-21s", "ext2")][
                "action_steps"
            ]
        )
        self.assertIn(
            "near the lower visible edge of the white tabletop, directly below "
            "the gray bowl in the image",
            rad_ext2,
        )
        self.assertNotRegex(rad_ext2.lower(), r"\b(?:forward|backward)\b")


class VideoTest(unittest.TestCase):
    @patch("src.pipeline.video._run")
    def test_split_caps_each_constant_rate_output_to_exact_frame_count(self, run) -> None:
        split_video(Path("source.mp4"), 60, 231, 60.0,
                    Path("input_video.mp4"), Path("target_video.mp4"))
        self.assertEqual(run.call_count, 2)
        input_command = run.call_args_list[0].args[0]
        target_command = run.call_args_list[1].args[0]
        self.assertEqual(input_command[input_command.index("-frames:v") + 1], "60")
        self.assertEqual(target_command[target_command.index("-frames:v") + 1], "171")
        self.assertTrue(any(
            "tpad=stop_mode=clone:stop_duration=1" in argument
            for argument in target_command
        ))


class IdentityTest(unittest.TestCase):
    def test_sample_id_uses_central_nine_digit_ordinal_contract(self) -> None:
        candidate = type("CandidateStub", (), {"ordinal": 1925})()
        self.assertEqual(
            sample_id(candidate),
            "Task_298_droid_language_conditioned_robot_task_completion_000001925",
        )


class TimingTest(unittest.TestCase):
    def _trajectory(self, path: Path, onset: int = 35, length: int = 300) -> None:
        state = np.zeros((length, 6), dtype=float)
        velocity = np.zeros((length, 6), dtype=float)
        state[onset:, 0] = 0.02
        velocity[onset:, 0] = 0.01
        enabled = np.zeros(length, dtype=bool)
        enabled[onset:] = True
        skipped = ~enabled
        with h5py.File(path, "w") as handle:
            handle.create_dataset("observation/robot_state/cartesian_position", data=state)
            handle.create_dataset("action/cartesian_velocity", data=velocity)
            handle.create_dataset("observation/controller_info/movement_enabled", data=enabled)
            handle.create_dataset("observation/timestamp/skip_action", data=skipped)

    def test_motion_and_video_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.h5"
            self._trajectory(path)
            length, onset = detect_motion_onset(path)
        self.assertEqual((length, onset), (300, 35))
        split = derive_split(length, onset, MediaProbe(1280, 720, 60.0, 299, 4.983))
        self.assertEqual(split.split_frame, 60)
        self.assertEqual(split.input_frames + split.target_frames, 299)

    def test_short_completion_future_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "insufficient_completion_future"):
            derive_split(150, 10, MediaProbe(1280, 720, 60.0, 149, 2.483))


class MetadataTest(unittest.TestCase):
    def fixture(self) -> dict:
        value = {
            "schema_version": "1.2",
            "sample_id": "Task_298_droid_language_conditioned_robot_task_completion_000001925",
            "task": {"id": "Task_298", "name": "droid_language_conditioned_robot_task_completion", "modality": "v2v"},
            "source": {"dataset": "DROID 1.0.1 720p subset", "split": "success", "sample_id": "uuid:ext1", "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example.mp4#camera=ext1"},
            "media": {
                "input": {"file": "input_video.mp4", "width": 1280, "height": 720, "fps": 60.0, "num_frames": 35},
                "target": {"file": "target_video.mp4", "width": 1280, "height": 720, "fps": 60.0, "num_frames": 264},
            },
            "pipeline": {"name": "droid_language_conditioned_robot_task_completion", "version": PIPELINE_VERSION, "commit": COMMIT},
            "optional": {"source_task": "Pick up the cup", "camera_role": "ext1"},
            "identity": {"sample_fingerprint": ""},
        }
        value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
        return value

    def test_contract_1_2_and_commit(self) -> None:
        value = self.fixture()
        validate_metadata(value, sample_id=value["sample_id"], expected_commit=COMMIT, require_1_2=True)

    def test_fingerprint_excludes_media_and_commit(self) -> None:
        value = self.fixture()
        baseline = value["identity"]["sample_fingerprint"]
        changed = copy.deepcopy(value)
        changed["pipeline"]["commit"] = "b" * 40
        changed["media"]["target"]["num_frames"] = 250
        self.assertEqual(compute_sample_fingerprint(changed), baseline)
        changed["optional"]["camera_role"] = "ext2"
        self.assertNotEqual(compute_sample_fingerprint(changed), baseline)

    def test_serialized_order_is_canonical(self) -> None:
        loaded = json.loads(json.dumps(self.fixture()))
        self.assertEqual(list(loaded), ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"])


class WorkflowScriptsTest(unittest.TestCase):
    def test_full_screen_collector_freezes_accepts_in_ordinal_order(self) -> None:
        module = load_script_module("collect_first_pass_accepted_records")
        rows = [
            {"ordinal": 9, "decision": "reject"},
            {
                "ordinal": 5,
                "decision": "candidate_accept",
                "source_uuid": "Lab+b",
                "camera_role": "ext2",
                "video_version_id": "v2",
                "record": {
                    "source_uuid": "Lab+b",
                    "camera_role": "ext2",
                    "video_version_id": "v2",
                    "annotation_record_digest": "b" * 64,
                },
            },
            {
                "ordinal": 2,
                "decision": "candidate_accept",
                "source_uuid": "Lab+a",
                "camera_role": "ext1",
                "video_version_id": "v1",
                "record": {
                    "source_uuid": "Lab+a",
                    "camera_role": "ext1",
                    "video_version_id": "v1",
                    "annotation_record_digest": "a" * 64,
                },
            },
        ]
        with patch.object(module, "validate_record", side_effect=lambda value: value):
            records, bindings, decisions = module.freeze_accepts(rows, 2)
        self.assertEqual(
            [binding["ordinal"] for binding in bindings],
            [2, 5],
        )
        self.assertEqual(
            [record["annotation_record_digest"] for record in records],
            ["a" * 64, "b" * 64],
        )
        self.assertEqual(decisions["candidate_accept"], 2)
        self.assertEqual(decisions["reject"], 1)

    def test_reproducibility_inventory_requires_complete_sorted_four_files(self) -> None:
        module = load_script_module("verify_reproducibility")
        names = ["input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"]
        sample_id = "Task_298_droid_language_conditioned_robot_task_completion_000000001"
        objects = [
            {"path": f"{sample_id}/{name}", "bytes": index + 1, "sha256": "a" * 64}
            for index, name in enumerate(names)
        ]
        inventory = {
            "schema": "tv2v-output-inventory/1",
            "task_id": "Task_298",
            "pipeline_commit": COMMIT,
            "sample_count": 1,
            "payload_object_count": 4,
            "payload_bytes": sum(item["bytes"] for item in objects),
            "objects": objects,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            self.assertEqual(module.load_inventory(path, COMMIT), inventory)
            inventory["objects"][1]["path"] = inventory["objects"][0]["path"]
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "path_order_invalid"):
                module.load_inventory(path, COMMIT)

    def test_candidate_inventory_is_digest_bound_and_ordinal_stable(self) -> None:
        identity = {
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/object",
            "version_id": "v1",
            "etag": "etag",
            "bytes": 10,
        }
        record = {
            "ordinal": 5,
            "manifest_index": 2,
            "camera_role": "ext2",
            "lab": "Lab",
            "relative_episode_prefix": "Lab/episode/",
            "metadata_key": "raw/metadata.json",
            "trajectory_key": "raw/trajectory.h5",
            "video_key": "raw/ext2.mp4",
            "source_uuid": "Lab+uuid",
            "source_task": "move cup",
            "raw_objects": {
                "metadata": {**identity, "uri": "s3://__OMNI_TV2V_BUCKET__/raw/metadata.json"},
                "trajectory": {**identity, "uri": "s3://__OMNI_TV2V_BUCKET__/raw/trajectory.h5"},
                "video": {**identity, "uri": "s3://__OMNI_TV2V_BUCKET__/raw/ext2.mp4"},
            },
        }
        inventory = seal_inventory(
            {
                "schema_version": "task298-full-candidate-inventory/1",
                "task": {
                    "id": "Task_298",
                    "name": "droid_language_conditioned_robot_task_completion",
                },
                "raw_manifest": identity,
                "record_count": 1,
                "records": [record],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            loaded = load_candidate_inventory(path)
            self.assertEqual(list(loaded), [5])
            self.assertEqual(loaded[5].camera_role, "ext2")
            inventory["records"][0]["source_task"] = "changed"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest_mismatch"):
                load_candidate_inventory(path)

    def test_generate_loads_frozen_ordinal_manifests(self) -> None:
        module = load_script_module("generate")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / "selection.json"
            selection.write_text(
                json.dumps({"samples": [{"ordinal": 8}, {"ordinal": 3}]}),
                encoding="utf-8",
            )
            self.assertEqual(module.load_ordinals(selection), [8, 3])
            inventory_builder = load_script_module("build_candidate_inventory")
            self.assertEqual(inventory_builder.load_ordinals(selection), [8, 3])
            retained = root / "retained.json"
            retained.write_text(
                json.dumps(
                    {
                        "retained_record_bindings": [
                            {"ordinal": 2, "record_digest": "a" * 64},
                            {"ordinal": 9, "record_digest": "b" * 64},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(module.load_ordinals(retained), [2, 9])

    def test_candidate_inventory_builder_uses_retained_order(self) -> None:
        module = load_script_module("build_candidate_inventory")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retained.json"
            path.write_text(
                json.dumps(
                    {
                        "retained_record_bindings": [
                            {"ordinal": 11, "record_digest": "a" * 64},
                            {"ordinal": 3, "record_digest": "b" * 64},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(module.load_ordinals(path), [11, 3])

    def test_candidate_inventory_caches_shared_trajectory_once(self) -> None:
        module = load_script_module("build_candidate_inventory")
        records = [
            {
                "trajectory_key": "raw/episode/trajectory.h5",
                "video_key": "raw/episode/ext1.mp4",
                "raw_objects": {
                    "trajectory": {"version_id": "trajectory-version"},
                    "video": {"version_id": "ext1-version"},
                },
            },
            {
                "trajectory_key": "raw/episode/trajectory.h5",
                "video_key": "raw/episode/ext2.mp4",
                "raw_objects": {
                    "trajectory": {"version_id": "trajectory-version"},
                    "video": {"version_id": "ext2-version"},
                },
            },
        ]
        self.assertEqual(
            module.unique_cache_objects(records),
            [
                ("raw/episode/trajectory.h5", "trajectory-version"),
                ("raw/episode/ext1.mp4", "ext1-version"),
                ("raw/episode/ext2.mp4", "ext2-version"),
            ],
        )

    def test_run_manifest_loader_uses_the_same_frozen_order(self) -> None:
        module = load_script_module("seal_run_manifest")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ordinals.json"
            path.write_text(
                json.dumps({"samples": [{"ordinal": 12}, {"ordinal": 5}]}),
                encoding="utf-8",
            )
            self.assertEqual(module.load_ordinals(path), [12, 5])

    def test_run_manifest_binds_gate_b_subset_and_gate_c_full_scope(self) -> None:
        module = load_script_module("seal_run_manifest")
        records = [
            {
                "source_uuid": "Lab+a",
                "camera_role": "ext1",
                "annotation_record_digest": "a" * 64,
            },
            {
                "source_uuid": "Lab+b",
                "camera_role": "ext2",
                "annotation_record_digest": "b" * 64,
            },
        ]
        annotation = {
            "schema_version": "task298-video-annotations/3",
            "annotation_policy": {},
            "records": records,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gate_b = root / "gate-b.json"
            gate_b.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "ordinal": 7,
                                "source_uuid": "Lab+b",
                                "camera_role": "ext2",
                                "record_digest": "b" * 64,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            module.validate_annotation_scope("gate-b", gate_b, annotation, [7])
            gate_c = root / "gate-c.json"
            gate_c.write_text(
                json.dumps(
                    {
                        "retained_record_bindings": [
                            {"ordinal": 1, "record_digest": "a" * 64},
                            {"ordinal": 2, "record_digest": "b" * 64},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            module.validate_annotation_scope("gate-c", gate_c, annotation, [1, 2])
            with self.assertRaisesRegex(ValueError, "count_or_order"):
                module.validate_annotation_scope("gate-c", gate_c, annotation, [2, 1])
            candidates = {
                1: SimpleNamespace(source_uuid="Lab+a", camera_role="ext1"),
                2: SimpleNamespace(source_uuid="Lab+b", camera_role="ext2"),
            }
            module.validate_annotation_scope(
                "gate-c", gate_c, annotation, [1, 2], candidates
            )
            candidates[2] = SimpleNamespace(source_uuid="Lab+a", camera_role="ext2")
            with self.assertRaisesRegex(ValueError, "candidate_annotation_identity"):
                module.validate_annotation_scope(
                    "gate-c", gate_c, annotation, [1, 2], candidates
                )

    def test_audit_ordinals_accept_selection_and_reject_duplicates(self) -> None:
        module = load_script_module("audit_generation")
        self.assertEqual(module.parse_ordinals("9,2,17"), [9, 2, 17])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(
                json.dumps({"samples": [{"ordinal": 4}, {"ordinal": 8}]}),
                encoding="utf-8",
            )
            self.assertEqual(module.parse_ordinals(str(path)), [4, 8])
            path.write_text(
                json.dumps(
                    {
                        "retained_record_bindings": [
                            {"ordinal": 3, "record_digest": "a" * 64},
                            {"ordinal": 7, "record_digest": "b" * 64},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(module.parse_ordinals(str(path)), [3, 7])
        with self.assertRaisesRegex(Exception, "unique nonnegative"):
            module.parse_ordinals("4,4")

    def test_publisher_enforces_exact_stage_prefixes(self) -> None:
        module = load_script_module("publish_generation")
        run_id = "a" * 64
        module.validate_prefix(
            f"validation/{module.TASK}/runs/{run_id}/gate-b/", "gate-b", run_id
        )
        module.validate_prefix(module.FINAL_PREFIX, "gate-c", run_id)
        with self.assertRaisesRegex(ValueError, "not_canonical"):
            module.validate_prefix(
                f"validation/{module.TASK}/runs/{run_id}/gate-c/", "gate-b", run_id
            )
        with self.assertRaisesRegex(ValueError, "not_canonical"):
            module.validate_prefix(
                f"{module.FINAL_PREFIX}runs/{run_id}/", "gate-c", run_id
            )
if __name__ == "__main__":
    unittest.main()
