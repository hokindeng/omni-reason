from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.config import HEIGHT, PANEL_HEIGHT, PANEL_WIDTH, POSITIONS, WIDTH  # noqa: E402
from src.pipeline.render import _canvas, instruction_card  # noqa: E402
from src.pipeline.source import load_design, validate_design  # noqa: E402


class Task383PipelineTests(unittest.TestCase):
    def test_sealed_design_is_valid_and_balanced(self) -> None:
        selection, inventory = load_design()
        self.assertEqual(len(selection["samples"]), 8)
        self.assertEqual(sorted(sample["correct_panel"] for sample in selection["samples"]), list("AABBCCDD"))
        self.assertEqual(len(inventory["shards"]), 4)

    def test_sample_ids_are_deterministic_first_n(self) -> None:
        selection, _ = load_design()
        ids = [f"Task_383_language_robot_video_matching_visualization_{sample['ordinal']:09d}" for sample in selection["samples"]]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids[0], "Task_383_language_robot_video_matching_visualization_000000000")
        self.assertEqual(ids[-1], "Task_383_language_robot_video_matching_visualization_000000007")

    def test_target_changes_only_correct_panel_gutter_in_raw_render(self) -> None:
        frames = []
        for color in ((80, 20, 20), (20, 80, 20), (20, 20, 80), (80, 80, 20)):
            image = Image.new("RGB", (PANEL_WIDTH, PANEL_HEIGHT), color)
            import io
            payload = io.BytesIO()
            image.save(payload, format="PNG")
            frames.append(payload.getvalue())
        input_frame = _canvas(frames, None)
        target_frame = _canvas(frames, 2)
        self.assertEqual(input_frame.size, (WIDTH, HEIGHT))
        for x, y in POSITIONS:
            self.assertEqual(input_frame.crop((x, y, x + PANEL_WIDTH, y + PANEL_HEIGHT)).tobytes(), target_frame.crop((x, y, x + PANEL_WIDTH, y + PANEL_HEIGHT)).tobytes())
        self.assertNotEqual(input_frame.tobytes(), target_frame.tobytes())

    def test_instruction_card_is_nonempty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "instruction.png"
            instruction_card("Put the marker in the pot", destination)
            with Image.open(destination) as image:
                self.assertEqual(image.size, (WIDTH, 180))
            self.assertGreater(destination.stat().st_size, 1000)

    def test_all_negative_candidates_have_complete_annotation_arrays(self) -> None:
        selection, _ = load_design()
        for sample in selection["samples"]:
            reference = selection["episodes"][sample["reference_episode"]]["annotations"][0].casefold()
            correct = ord(sample["correct_panel"]) - ord("A")
            for index, key in enumerate(sample["candidates"]):
                annotations = selection["episodes"][key]["annotations"]
                self.assertEqual(len(annotations), 3)
                if index != correct:
                    self.assertNotIn(reference, {value.casefold() for value in annotations if value})

    def test_candidate_task_families_are_pairwise_distinct(self) -> None:
        selection, _ = load_design()
        for sample in selection["samples"]:
            families = [selection["episodes"][key]["task_family"] for key in sample["candidates"]]
            self.assertEqual(len(families), 4)
            self.assertEqual(len(set(families)), 4, msg=f"sample {sample['ordinal']} repeats {families}")

    def test_repeated_task_family_fails_closed(self) -> None:
        selection, inventory = load_design()
        invalid = copy.deepcopy(selection)
        invalid["samples"][4]["candidates"][2] = "e06"
        with self.assertRaisesRegex(ValueError, "pairwise distinct"):
            validate_design(invalid, inventory)


if __name__ == "__main__":
    unittest.main()
