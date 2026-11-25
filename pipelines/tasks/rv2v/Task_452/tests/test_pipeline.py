from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import chess

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from src.config import TASK_ID, TASK_NAME  # noqa: E402
from src.output import sample_id  # noqa: E402
from src.render import render_board, timeline  # noqa: E402
from src.selection import validate_selection  # noqa: E402
from src.source import _pop_match, _pending_key, parse_puzzle, replay_states  # noqa: E402
from scripts.build_stage_evidence import write_stage_create_only  # noqa: E402


class Task452PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = [
            "00008", "r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24",
            "f2g3 e6e7 b2b1 b3c1 b1c1 h6c1", "1939", "77", "95", "10000",
            "crushing hangingPiece long middlegame", "https://lichess.org/787zsVup/black#48", "", "",
        ]

    def test_sample_id_is_task_bound(self) -> None:
        self.assertEqual(sample_id(17), f"{TASK_ID}_{TASK_NAME}_000000017")

    def test_setup_move_is_not_part_of_target_solution(self) -> None:
        rejection: Counter[str] = Counter()
        puzzle = parse_puzzle(self.row, rejection)
        self.assertIsNotNone(puzzle)
        _, states = replay_states(puzzle.json())
        self.assertEqual(len(states), len(puzzle.moves))
        self.assertEqual(len(states) - 1, puzzle.solution_plies)

    def test_mate_in_one_is_excluded(self) -> None:
        row = list(self.row)
        row[7] += " mateIn1"
        rejection: Counter[str] = Counter()
        self.assertIsNone(parse_puzzle(row, rejection))
        self.assertEqual(rejection["mate_in_one"], 1)

    def test_pairing_is_same_split_motif_and_within_distance(self) -> None:
        rejection: Counter[str] = Counter()
        left = parse_puzzle(self.row, rejection)
        right_row = [
            "00dTd", "3r4/ppp1Q3/1b2kP2/8/4qp2/P1Pr4/1P3P2/1K2N3 b - - 5 31",
            "e6d5 e7d8 d5c6 e1d3", "2010", "84", "90", "1042",
            "advantage endgame hangingPiece short", "https://lichess.org/UVi7iEcB/black#62", "", "",
        ]
        right = parse_puzzle(right_row, rejection)
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        object.__setattr__(right, "split", left.split)
        pending = defaultdict(list)
        pending[_pending_key(left)].append(left)
        self.assertEqual(_pop_match(pending, right), left)

    def test_render_contract(self) -> None:
        board = chess.Board()
        image = render_board(board, "white", None)
        self.assertEqual(image.size, (512, 512))
        frames = timeline([(board, None)], "white")
        self.assertEqual(len(frames), 48)

    def test_frozen_selection_when_present(self) -> None:
        path = TASK_ROOT / "design" / "gate_b_selection.json"
        if not path.exists():
            self.skipTest("selection is generated after the bounded census")
        value = json.loads(path.read_text(encoding="utf-8"))
        validate_selection(value)
        self.assertEqual(len(value["formal_validation"]), 8)

    def test_prompt_is_english_and_in_world(self) -> None:
        prompt = (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8").strip()
        self.assertEqual(
            prompt,
            "Apply the tactical idea demonstrated in the reference game to solve the "
            "current chess puzzle. Show the complete sequence of moves from the current "
            "position, including both sides' responses.",
        )
        self.assertTrue(prompt.isascii())

    def test_stage_writer_preserves_embedded_metadata_order(self) -> None:
        value = {"metadata": {"schema_version": "1.0", "sample_id": "example", "task": {}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage.json"
            self.assertEqual(write_stage_create_only(path, value), "created")
            self.assertEqual(
                list(json.loads(path.read_bytes().decode("utf-8"))["metadata"]),
                ["schema_version", "sample_id", "task"],
            )
            self.assertEqual(write_stage_create_only(path, value), "verified-existing")


if __name__ == "__main__":
    unittest.main()
