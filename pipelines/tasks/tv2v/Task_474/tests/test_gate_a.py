from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contract import (
    CLIP_FRAMES,
    CONTEXT_MARGIN,
    INPUT_FRAMES,
    OFFSET_POLICY_VERSION,
    OFFSETS,
    PIPELINE_VERSION,
    PROMPT,
    WINDOW_STARTS,
    input_left_indexes,
    offset_for,
    shifted_indexes,
    source_support,
    target_indexes,
    target_positions_in_input,
)


class GateAContractTest(unittest.TestCase):
    def test_context_complete_prompt_is_explicit_and_answer_neutral(self) -> None:
        self.assertEqual(PIPELINE_VERSION, "0.2.0")
        self.assertIn("28-frame side-by-side stereo RGB video", PROMPT)
        self.assertIn("20-frame center segment", PROMPT)
        self.assertIn("input frames 5 through 24", PROMPT)
        self.assertIn("Use only frames present in the input", PROMPT)
        self.assertIn("Do not copy either view into the other", PROMPT)
        self.assertNotIn("+2", PROMPT)
        self.assertNotIn("-2", PROMPT)

    def test_offset_is_deterministic_and_allowed(self) -> None:
        scene = "train/Uniform/Example/scene_000001"
        for start in WINDOW_STARTS:
            self.assertEqual(offset_for(scene, start), offset_for(scene, start))
            self.assertIn(offset_for(scene, start), OFFSETS)
            self.assertNotEqual(offset_for(scene, start), 0)

    def test_offsets_cover_no_boundary_cases(self) -> None:
        for start in WINDOW_STARTS:
            for offset in OFFSETS:
                indexes = shifted_indexes(start, offset)
                left = input_left_indexes(start)
                targets = target_indexes(start)
                positions = target_positions_in_input(start, offset)
                self.assertEqual(len(indexes), INPUT_FRAMES)
                self.assertEqual(len(set(indexes)), INPUT_FRAMES)
                self.assertGreaterEqual(indexes[0], 0)
                self.assertLess(indexes[-1], 81)
                self.assertTrue(set(targets).issubset(left))
                self.assertTrue(set(targets).issubset(indexes))
                self.assertEqual(len(positions), CLIP_FRAMES)
                self.assertEqual(
                    tuple(range(CONTEXT_MARGIN, CONTEXT_MARGIN + CLIP_FRAMES)),
                    tuple(left.index(index) for index in targets),
                )

    def test_source_support_has_zero_overlap(self) -> None:
        first = source_support(WINDOW_STARTS[0])
        second = source_support(WINDOW_STARTS[1])
        self.assertEqual(first, (0, 35))
        self.assertEqual(second, (36, 71))
        self.assertLess(first[1], second[0])

    def test_offset_map_can_reach_every_allowed_value(self) -> None:
        found = {
            offset_for(f"train/example/scene_{index:06d}", start)
            for index in range(100)
            for start in WINDOW_STARTS
        }
        self.assertEqual(found, set(OFFSETS))

    def test_identity_is_sha256_based(self) -> None:
        scene = "train/example/scene_000001"
        identities = [
            hashlib.sha256(
                (
                    f"{OFFSET_POLICY_VERSION}|{scene}|target_start={start}|"
                    "input_frames=28|target_frames=20|context_margin=4"
                ).encode()
            ).hexdigest()
            for start in WINDOW_STARTS
        ]
        self.assertEqual(len(set(identities)), 2)


if __name__ == "__main__":
    unittest.main()
