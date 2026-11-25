from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.pipeline.config import (
    CANONICAL_ROUTE_SPEED,
    DOOR_CENTER_Y,
    HISTORY_FRAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    PROMPT,
    REFERENCE_PATH,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    WALL_CENTER_X,
)
from src.pipeline.media import decode_png, write_png
from src.pipeline.route import plan_canonical_route, render_route


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]


class Task470Rv2vContractTests(unittest.TestCase):
    def test_input_contract_has_no_goal_panel(self) -> None:
        self.assertEqual(INPUT_WIDTH, SOURCE_WIDTH)
        self.assertEqual(INPUT_HEIGHT, SOURCE_HEIGHT)
        self.assertEqual(HISTORY_FRAMES, 16)
        self.assertNotIn("panel", PROMPT.lower())
        self.assertIn("reference image", PROMPT.lower())
        self.assertIn("canonical shortest route", PROMPT.lower())
        self.assertIn("exact center", PROMPT.lower())
        self.assertEqual(REFERENCE_PATH, "reference/goal_state.png")

    def test_canonical_route_is_unique_and_exact(self) -> None:
        start = np.array([45.25, 162.75], dtype=np.float32)
        goal = np.array([181.5, 137.25], dtype=np.float32)
        first = plan_canonical_route(start, goal)
        second = plan_canonical_route(start, goal)
        doorway = np.array([WALL_CENTER_X, DOOR_CENTER_Y], dtype=np.float32)
        self.assertTrue(np.array_equal(first.positions, second.positions))
        self.assertEqual(first.positions_sha256, second.positions_sha256)
        self.assertTrue(
            np.array_equal(first.positions[first.first_leg_frames - 1], doorway)
        )
        self.assertTrue(np.array_equal(first.positions[-1], goal))
        steps = np.linalg.norm(
            np.diff(np.concatenate((start[None, :], first.positions), axis=0), axis=0),
            axis=1,
        )
        self.assertTrue(np.all(steps <= CANONICAL_ROUTE_SPEED + 1e-5))
        self.assertEqual(
            hashlib.sha256(render_route(first).tobytes()).hexdigest(),
            hashlib.sha256(render_route(second).tobytes()).hexdigest(),
        )

    def test_goal_reference_png_is_lossless_and_deterministic(self) -> None:
        frame = np.arange(SOURCE_HEIGHT * SOURCE_WIDTH * 3, dtype=np.uint8).reshape(
            SOURCE_HEIGHT, SOURCE_WIDTH, 3
        )
        with tempfile.TemporaryDirectory(prefix="task470-png-test-") as directory:
            root = Path(directory)
            first = root / "first.png"
            second = root / "second.png"
            write_png(first, frame)
            write_png(second, frame)
            first_facts, decoded = decode_png(first)
            second_facts, _ = decode_png(second)
        self.assertTrue(np.array_equal(decoded, frame))
        self.assertEqual(first_facts, second_facts)
        self.assertEqual(first_facts.width, SOURCE_WIDTH)
        self.assertEqual(first_facts.height, SOURCE_HEIGHT)

    def test_vendored_metadata_contract_is_canonical(self) -> None:
        for relative in ("core/__init__.py", "core/base.py"):
            task_payload = (TASK_ROOT / relative).read_bytes()
            canonical_payload = (
                REPOSITORY_ROOT / "reference" / "metadata_contract" / relative
            ).read_bytes()
            self.assertEqual(
                hashlib.sha256(task_payload).hexdigest(),
                hashlib.sha256(canonical_payload).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
