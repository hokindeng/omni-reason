from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import (
    TASK_NAME,
    build_prompt,
    load_selection,
    normalize_action,
    task261_sample_id,
    task264_sample_id,
)
from scripts.publish_validation import parse_prefix, registered_prefix


class PipelineTests(unittest.TestCase):
    def test_sample_id_mapping(self) -> None:
        self.assertEqual(
            task261_sample_id("000000123"),
            f"Task_261_{TASK_NAME}_000000123",
        )
        self.assertEqual(
            task264_sample_id("000000123"),
            "Task_264_robot_masked_action_visualization_000000123",
        )
        with self.assertRaises(ValueError):
            task261_sample_id("123")

    def test_prompt_contains_normalized_action(self) -> None:
        action = normalize_action("  open  the\n drawer ")
        self.assertEqual(action, "open the drawer")
        prompt = build_prompt(action)
        self.assertIn("open the drawer", prompt)
        self.assertIn("first-frame Reference", prompt)
        self.assertIn("masked Input", prompt)

    def test_selection_requires_exact_eight_unique_units(self) -> None:
        samples = [
            {
                "source_ordinal": index,
                "source_id": f"{index:09d}",
                "action_family": "test",
            }
            for index in range(8)
        ]
        document = {
            "schema": "rv2v-gate-b-selection/1",
            "task_id": "Task_261",
            "task_name": TASK_NAME,
            "selection_policy": "test",
            "source_id_sha256": "0" * 64,
            "samples": samples,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selection.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            self.assertEqual(len(load_selection(path)), 8)
            document["samples"][7]["source_id"] = "000000006"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_selection(path)


    def test_validation_prefix_is_generation_run_bound(self) -> None:
        run_id = "a" * 64
        prefix = registered_prefix(run_id)
        self.assertEqual(
            prefix,
            "s3://__OMNI_RV2V_BUCKET__/validation/"
            "Task_261_masked_visual_action_conditioned_video_generation/"
            f"runs/{run_id}/gate-b/",
        )
        self.assertEqual(parse_prefix(prefix, run_id)[0], "__OMNI_RV2V_BUCKET__")
        with self.assertRaises(ValueError):
            parse_prefix(prefix, "b" * 64)
        with self.assertRaises(ValueError):
            registered_prefix("not-a-digest")

if __name__ == "__main__":
    unittest.main()
