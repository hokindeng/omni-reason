from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.grounding import prompt_for_record, prompt_sha256  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    load_gate_b_selection,
    select_records,
    sha256_file,
)
from src.pipeline.render import (  # noqa: E402
    decoded_bgr_sha256,
    one_to_two_partition,
    render_prediction_pair,
)

SELECTION = PIPELINE_ROOT / "config" / "validation_selection.json"


class FrozenContractTests(unittest.TestCase):
    def test_prompt_policy_digest_and_clean_instruction(self) -> None:
        payload = json.dumps(
            config.prompt_policy_config(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(hashlib.sha256(payload).hexdigest(), config.PROMPT_POLICY_SHA256)
        policy = config.prompt_policy_config()
        self.assertFalse(policy["force_direction_disclosed"])
        self.assertFalse(policy["force_magnitude_disclosed"])
        self.assertFalse(policy["force_annotation_requested"])
        self.assertEqual(policy["scope"], "scene_level")
        self.assertEqual(policy["template_placeholders"], [])
        self.assertFalse(policy["specifies_object"])
        self.assertEqual(
            policy["target_timeline_instruction"], "predict_clean_future_motion"
        )

    def test_prompt_is_identical_without_object_force_or_marker(self) -> None:
        records = [
            {
                "domain": "balls",
                "force": {
                    "target_coordx": 416.0,
                    "target_coordy": 360.0,
                    "target_indirect_force_angle": 73.125,
                    "target_indirect_force_magnitude": 4.875,
                },
            },
            {
                "domain": "dominos",
                "force": {"target_coordx": 100.0, "target_coordy": 100.0},
            },
        ]
        prompts = [prompt_for_record(record) for record in records]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(
            prompts[0],
            "Predict the future motion in this scene. Continue the observed clip "
            "while preserving the scene, camera, and appearance.",
        )
        for retired in (
            "ball",
            "domino",
            "force",
            "arrow",
            "circle",
            "marker",
            "direction",
            "magnitude",
            "73.125",
            "4.875",
        ):
            self.assertNotIn(retired, prompts[0].lower())
        self.assertEqual(prompt_sha256(records[0]), prompt_sha256(records[1]))

    def test_renderer_digest_and_one_to_two_contract(self) -> None:
        payload = json.dumps(
            config.renderer_config(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(hashlib.sha256(payload).hexdigest(), config.RENDERER_CONFIG_SHA256)
        renderer = config.renderer_config()
        self.assertEqual(
            renderer["target"]["timeline"],
            "official_suffix_from_one_third_boundary",
        )
        self.assertFalse(renderer["target"]["replays_input_prefix"])
        self.assertFalse(renderer["target"]["added_annotation"])
        self.assertFalse(renderer["target"]["force_circle_or_arrow"])
        partition = renderer["one_to_two_partition"]
        self.assertEqual(
            partition["method"], "floor_decoded_source_frame_count_div_3_v1"
        )
        self.assertEqual(partition["requested_input_target_ratio"], "1:2")
        self.assertEqual(partition["integer_remainder_assignment"], "target")
        self.assertTrue(partition["applies_to_every_candidate"])
        self.assertFalse(partition["collision_or_motion_detection_used"])
        self.assertFalse(partition["can_filter_rows"])

    def test_renderer_and_population_have_no_eligibility_restriction(self) -> None:
        selection = config.renderer_config()["selection"]
        self.assertFalse(selection["semantic_direction_filter_applied"])
        self.assertFalse(selection["agent_defined_eligibility_threshold_applied"])
        self.assertFalse(selection["duration_filter_applied"])
        self.assertFalse(selection["collision_timing_filter_applied"])
        self.assertEqual(selection["excluded_rows"], 0)
        self.assertTrue(selection["all_candidate_rows_retained"])
        self.assertEqual(config.EXPECTED_RELEASE_COUNT, 12_000)
        self.assertEqual(config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT, 7_492)
        self.assertEqual(config.EXPECTED_GENERATION_COUNT, 7_492)
        self.assertEqual(config.EXPECTED_GENERATION_DOMAIN_COUNTS, {"balls": 4_492, "dominos": 3_000})
        self.assertNotIn("plants", config.EXPECTED_CANDIDATE_DOMAIN_COUNTS)

    def test_retired_detector_and_exclusion_artifacts_are_not_active(self) -> None:
        self.assertFalse((PIPELINE_ROOT / "config" / "semantic_audit.jsonl").exists())
        self.assertFalse((PIPELINE_ROOT / "config" / "duration_exclusions.json").exists())
        self.assertFalse((PIPELINE_ROOT / "src" / "pipeline" / "semantic_audit.py").exists())
        render_text = (PIPELINE_ROOT / "src" / "pipeline" / "render.py").read_text()
        self.assertNotIn("detect_motion_onset", render_text)
        self.assertNotIn("displacement_threshold", render_text)
        self.assertNotIn("changed_fraction_threshold", render_text)

    def test_frozen_global_id_policy_is_one_based(self) -> None:
        self.assertEqual(
            f"{config.SAMPLE_PREFIX}{1:09d}", f"{config.SAMPLE_PREFIX}000000001"
        )
        self.assertEqual(
            f"{config.SAMPLE_PREFIX}{config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT:09d}",
            f"{config.SAMPLE_PREFIX}000007492",
        )


class SelectionTests(unittest.TestCase):
    def test_gate_b_roster_is_exact_stable_and_contains_sample_eight(self) -> None:
        ids = load_gate_b_selection(SELECTION)
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids)), 8)
        self.assertEqual(
            [int(item.rsplit("_", 1)[1]) for item in ids],
            [6361, 3340, 6054, 6327, 3587, 6418, 6478, 6675],
        )
        self.assertEqual(ids[0], config.FORMER_MARKER_MISMATCH_SAMPLE_ID)
        self.assertTrue(ids[-1].endswith("000006675"))

    def test_former_arrow_mismatch_is_selectable_without_annotation(self) -> None:
        sample_id = config.FORMER_MARKER_MISMATCH_SAMPLE_ID
        rows = [{"sample_id": sample_id, "ordinal": 6361}]
        self.assertEqual(select_records(rows, default_ids=[sample_id]), rows)
        self.assertEqual(select_records(rows, default_ids=[], ordinals=[6361]), rows)

    def test_full_retains_every_candidate(self) -> None:
        rows = [
            {"sample_id": "a", "ordinal": 1, "domain": "balls", "split": "train"},
            {"sample_id": "b", "ordinal": 2, "domain": "balls", "split": "test"},
            {
                "sample_id": "c",
                "ordinal": 3,
                "domain": "dominos",
                "split": "validation",
            },
        ]
        with (
            patch.object(config, "EXPECTED_GENERATION_COUNT", 3),
            patch.object(
                config,
                "EXPECTED_GENERATION_DOMAIN_COUNTS",
                {"balls": 2, "dominos": 1},
            ),
            patch.object(
                config,
                "EXPECTED_GENERATION_SPLIT_COUNTS",
                {"train": 1, "validation": 1, "test": 1},
            ),
        ):
            self.assertEqual(
                select_records(rows, default_ids=[], all_candidates=True), rows
            )

    def test_first_n_and_sparse_selection_preserve_global_ids(self) -> None:
        rows = [
            {"sample_id": f"sample-{index}", "ordinal": index}
            for index in range(5)
        ]
        defaults = ["sample-3", "sample-1", "sample-4"]
        self.assertEqual(
            [
                item["ordinal"]
                for item in select_records(rows, default_ids=defaults, first_n=2)
            ],
            [3, 1],
        )
        self.assertEqual(
            [
                item["ordinal"]
                for item in select_records(rows, default_ids=defaults, ordinals=[4, 0])
            ],
            [4, 0],
        )
        with self.assertRaises(ValueError):
            select_records(rows, default_ids=defaults, ordinals=[1, 1])
        with self.assertRaises(ValueError):
            select_records(rows, default_ids=defaults, first_n=0)


class OneToTwoPolicyTests(unittest.TestCase):
    def test_balls_source_uses_floor_one_third_boundary(self) -> None:
        with patch(
            "src.pipeline.render._source_properties",
            return_value=(config.WIDTH, config.HEIGHT, config.FPS, 182),
        ):
            partition = one_to_two_partition(Path("unused.mp4"))
        self.assertEqual(partition["frame_index"], 60)
        self.assertEqual(partition["input_frame_count"], 60)
        self.assertEqual(partition["target_frame_count"], 122)

    def test_dominos_source_splits_exactly_one_to_two(self) -> None:
        with patch(
            "src.pipeline.render._source_properties",
            return_value=(config.WIDTH, config.HEIGHT, config.FPS, 105),
        ):
            partition = one_to_two_partition(Path("unused.mp4"))
        self.assertEqual(partition["frame_index"], 35)
        self.assertEqual(partition["input_frame_count"], 35)
        self.assertEqual(partition["target_frame_count"], 70)
        self.assertEqual(partition["input_prefix_frame_indices_inclusive"], [0, 34])
        self.assertEqual(partition["target_suffix_frame_indices_inclusive"], [35, 104])
        self.assertFalse(partition["collision_or_motion_detection_used"])
        self.assertFalse(partition["can_filter_rows"])


@unittest.skipUnless(
    importlib.util.find_spec("imageio_ffmpeg") is not None,
    "imageio-ffmpeg is required for the codec smoke test",
)
class CodecSmokeTests(unittest.TestCase):
    def test_input_and_target_partition_source_one_to_two(self) -> None:
        from src.pipeline.render import open_writer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mp4"
            writer = open_writer(
                source, width=config.WIDTH, height=config.HEIGHT, fps=config.FPS
            )
            try:
                for frame_index in range(71):
                    frame = np.zeros((config.HEIGHT, config.WIDTH, 3), dtype=np.uint8)
                    left = 180 + frame_index
                    frame[220:260, left : left + 40] = (80, 150, 220)
                    cv2.line(
                        frame,
                        (left + 4, 224),
                        (left + 34, 254),
                        (250, 40, 90),
                        3,
                    )
                    writer.send(frame)
            finally:
                writer.close()
            input_path = root / "input.mp4"
            target_path = root / "target.mp4"
            facts, partition = render_prediction_pair(source, input_path, target_path)
            self.assertEqual(facts["input"]["num_frames"], 23)
            self.assertEqual(facts["target"]["num_frames"], 48)
            self.assertEqual(partition["frame_index"], 23)
            self.assertEqual(partition["input_prefix_frame_indices_inclusive"], [0, 22])
            self.assertEqual(partition["target_suffix_frame_indices_inclusive"], [23, 70])
            self.assertEqual(
                partition["source_decoded_bgr_sha256"], decoded_bgr_sha256(source)
            )
            self.assertFalse(partition["partition_has_overlap"])
            self.assertFalse(partition["partition_has_gap"])
            reproduction_input = root / "reproduction-input.mp4"
            reproduction_target = root / "reproduction-target.mp4"
            reproduced_facts, reproduced_partition = render_prediction_pair(
                source, reproduction_input, reproduction_target
            )
            self.assertEqual(reproduced_facts, facts)
            self.assertEqual(reproduced_partition, partition)
            self.assertEqual(sha256_file(reproduction_input), sha256_file(input_path))
            self.assertEqual(sha256_file(reproduction_target), sha256_file(target_path))
            target_capture = cv2.VideoCapture(str(target_path))
            source_capture = cv2.VideoCapture(str(source))
            try:
                source_capture.set(cv2.CAP_PROP_POS_FRAMES, 23)
                source_ok, source_split_frame = source_capture.read()
                target_ok, target_first_frame = target_capture.read()
                self.assertTrue(source_ok)
                self.assertTrue(target_ok)
                self.assertLess(
                    float(np.mean(cv2.absdiff(source_split_frame, target_first_frame))),
                    2.0,
                )
            finally:
                target_capture.release()
                source_capture.release()


if __name__ == "__main__":
    unittest.main()
