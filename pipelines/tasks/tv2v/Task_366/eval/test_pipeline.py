"""Deterministic unit tests for the Task 366 pipeline contract."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.inventory import (  # noqa: E402
    build_candidate_inventory,
    canonical_sha256,
    validate_candidate_inventory,
    validate_candidate_selection,
)
from src.pipeline.pipeline import plan_windows, split_dense_runs  # noqa: E402


class WindowPlanTests(unittest.TestCase):
    def test_frozen_boundaries(self) -> None:
        for n in range(0, 20):
            self.assertEqual(plan_windows(n), [], f"plan_windows({n}) should be empty")
        self.assertEqual(plan_windows(20), [(0, 20, "preserve")])
        self.assertEqual(plan_windows(81), [(0, 81, "preserve")])
        self.assertEqual(plan_windows(160), [(0, 160, "preserve")])
        self.assertEqual(
            plan_windows(161),
            [(0, 81, "full"), (80, 161, "tail_overlap")],
        )
        self.assertEqual(
            plan_windows(162),
            [(0, 81, "full"), (81, 162, "full")],
        )
        self.assertEqual(
            plan_windows(243),
            [(0, 81, "full"), (81, 162, "full"), (162, 243, "full")],
        )
        self.assertEqual(
            plan_windows(244),
            [
                (0, 81, "full"),
                (81, 162, "full"),
                (162, 243, "full"),
                (163, 244, "tail_overlap"),
            ],
        )

    def test_every_long_window_is_81_and_covers_tail(self) -> None:
        for frame_count in range(161, 5_000):
            windows = plan_windows(frame_count)
            self.assertTrue(all(end - start == 81 for start, end, _ in windows))
            self.assertEqual(windows[0][:2], (0, 81))
            self.assertEqual(windows[-1][1], frame_count)
            self.assertEqual(windows[-1][2], "full" if frame_count % 81 == 0 else "tail_overlap")


class DenseRunTests(unittest.TestCase):
    def test_gap_starts_a_new_run(self) -> None:
        records = [
            {"frame_idx": 0, "id": 3},
            {"frame_idx": 2, "id": 2},
            {"frame_idx": 4, "id": 1},
            {"frame_idx": 10, "id": 4},
        ]
        step, runs = split_dense_runs(records)
        self.assertEqual(step, 2)
        self.assertEqual([[item["frame_idx"] for item in run] for run in runs], [[0, 2, 4], [10]])


class CandidateInventoryTests(unittest.TestCase):
    @staticmethod
    def _record(
        *, image_id: int, capture: int, sequence: str, camera: str, frame_idx: int
    ) -> dict[str, object]:
        return {
            "id": image_id,
            "capture": capture,
            "seq_name": sequence,
            "camera": camera,
            "frame_idx": frame_idx,
            "width": 334,
            "height": 512,
            "subject": 1,
        }

    def test_short_runs_produce_no_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            interleaved = [
                self._record(image_id=11, capture=2, sequence="seq-b", camera="400", frame_idx=0),
                self._record(image_id=21, capture=1, sequence="seq-a", camera="401", frame_idx=0),
                self._record(image_id=12, capture=2, sequence="seq-b", camera="400", frame_idx=2),
                self._record(image_id=22, capture=1, sequence="seq-a", camera="401", frame_idx=1),
                self._record(image_id=13, capture=2, sequence="seq-b", camera="400", frame_idx=4),
            ]
            paths: dict[str, Path] = {}
            identities: dict[str, dict[str, object]] = {}
            for split in ("train", "val", "test"):
                path = root / f"{split}.json"
                path.write_text(json.dumps({"images": interleaved}), encoding="utf-8")
                paths[split] = path
                identities[split] = {
                    "uri": f"s3://example/{split}.json",
                    "version_id": f"version-{split}",
                    "sha256": split * 8,
                }

            inventory = build_candidate_inventory(paths, identities)
            self.assertEqual(inventory["summary"]["camera_sequence_groups"], 6)
            self.assertEqual(inventory["summary"]["dense_runs"], 6)
            self.assertEqual(inventory["summary"]["candidate_count"], 0)
            self.assertEqual(inventory["candidates"], [])

    def test_interleaved_official_records_are_grouped_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            interleaved = [
                self._record(image_id=i, capture=1, sequence="seq-a", camera="400", frame_idx=i)
                for i in range(25)
            ]
            paths: dict[str, Path] = {}
            identities: dict[str, dict[str, object]] = {}
            for split in ("train", "val", "test"):
                path = root / f"{split}.json"
                path.write_text(json.dumps({"images": interleaved}), encoding="utf-8")
                paths[split] = path
                identities[split] = {
                    "uri": f"s3://example/{split}.json",
                    "version_id": f"version-{split}",
                    "sha256": split * 8,
                }

            first = build_candidate_inventory(paths, identities)
            second = build_candidate_inventory(paths, identities)
            candidates = validate_candidate_inventory(first)

            self.assertEqual(first, second)
            self.assertEqual(first["summary"]["camera_sequence_groups"], 3)
            self.assertEqual(first["summary"]["dense_runs"], 3)
            self.assertEqual(first["summary"]["candidate_count"], 3)
            self.assertEqual(candidates[0]["frame_count"], 25)
            self.assertEqual(candidates[0]["window_kind"], "preserve")
            self.assertEqual(
                [item["candidate_index"] for item in candidates],
                list(range(3)),
            )

    def test_representative_selection_is_bound_to_inventory(self) -> None:
        payload = {
            "schema_version": "task366-candidate-selection/1",
            "task": {
                "id": "Task_366",
                "name": "frame_aligned_bimanual_hand_skeleton_overlay",
            },
            "source_inventory_sha256": "a" * 64,
            "source_inventory_candidate_count": 10,
            "candidates": [
                {
                    "candidate_index": 2,
                    "split": "test",
                    "capture": 1,
                    "sequence": "sequence-a",
                    "camera": "400001",
                    "run_index": 0,
                    "window_index": 0,
                },
                {
                    "candidate_index": 7,
                    "split": "test",
                    "capture": 1,
                    "sequence": "sequence-b",
                    "camera": "400002",
                    "run_index": 0,
                    "window_index": 1,
                },
            ],
        }
        payload["selection_sha256"] = canonical_sha256(payload)
        self.assertEqual(
            [item["candidate_index"] for item in validate_candidate_selection(payload)],
            [2, 7],
        )
        payload["candidates"][0]["candidate_index"] = 3
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate_candidate_selection(payload)


if __name__ == "__main__":
    unittest.main()
