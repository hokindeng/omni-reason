from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    clean_instruction,
    load_rights_manifest,
    load_source_plan,
    sample_name,
    select_candidates,
    select_requested_candidates,
    write_new_or_same,
)


class Task641PipelineTests(unittest.TestCase):
    def test_clean_instruction_removes_time_range_annotations(self) -> None:
        cases = {
            "Between (00:48 - 00:56) make the screen part flicker.":
                "Make the screen part flicker.",
            "Replace the text with \"teacher Bim Bom\" 00: 00-00: 06 sec.":
                "Replace the text with \"teacher Bim Bom\"",
            "From 0:01 - 0:10 change the background of this person to green":
                "Change the background of this person to green",
            "Extract between 00:55 - 01:01 and place smoke behind the trees.":
                "Place smoke behind the trees.",
            "Change the title of the book to 00:07-00:12 sec.":
                "Change the title of the book",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(clean_instruction(source), expected)

    def test_clean_instruction_covers_frozen_plan(self) -> None:
        time_range = re.compile(
            r"(?i)\d{1,2}\s*:\s*\d{1,2}\s*(?:-|–|—|to)\s*"
            r"\d{1,2}\s*:\s*\d{1,2}"
        )
        rows = load_source_plan()
        self.assertTrue(any(time_range.search(row["instruction"]) for row in rows))
        self.assertTrue(
            all(not time_range.search(clean_instruction(row["instruction"])) for row in rows)
        )

    def test_frozen_plan_and_rights_census(self) -> None:
        rows = load_source_plan()
        rights = load_rights_manifest(
            TASK_ROOT
            / "source_manifests"
            / "2026-09-23_rights_manifest.jsonl",
            rows,
        )

        self.assertEqual(len(rows), 266)
        self.assertEqual(len(rights), 266)
        self.assertEqual(
            Counter(row["official_split"] for row in rows),
            Counter({"train": 180, "validation": 24, "test": 62}),
        )
        self.assertEqual(
            Counter(record["status"] for record in rights.values()),
            Counter({"APPROVED_FOR_TASK": 266}),
        )

    def test_expansion_preserves_legacy_ordinals(self) -> None:
        rows = load_source_plan()
        legacy_rows = [
            json.loads(line)
            for line in (
                TASK_ROOT
                / "source_manifests"
                / "2026-09-20_anakin_swap_source_plan.jsonl"
            ).read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(rows[:183], [dict(row, candidate_ordinal=i) for i, row in enumerate(legacy_rows, 1)])
        self.assertEqual(sample_name(rows[0]), "Task_641_anakin_local_appearance_swap_000000001")
        self.assertEqual(sample_name(rows[182]), "Task_641_anakin_local_appearance_swap_000000183")
        self.assertTrue(rows[183]["videosham_url_match"])
        self.assertTrue(rows[183]["videosham_overlap_inclusion_authorized"])
        self.assertIn("/videosham-overlap/", rows[183]["raw_prefix"])
        self.assertTrue(all("raw_prefix" not in row for row in rows[:183]))
        self.assertTrue(
            all("/videosham-overlap/" in row["raw_prefix"] for row in rows[183:])
        )
        self.assertEqual(sample_name(rows[183]), "Task_641_anakin_local_appearance_swap_000000184")

    def test_first_n_keeps_frozen_identity(self) -> None:
        rows = load_source_plan()
        selected = select_candidates(rows, 3)

        self.assertEqual(
            [row["sample_id"] for row in selected],
            ["9my8d9", "4dvxj4", "4dpoj4"],
        )
        self.assertEqual(
            [sample_name(row) for row in selected],
            [
                "Task_641_anakin_local_appearance_swap_000000001",
                "Task_641_anakin_local_appearance_swap_000000002",
                "Task_641_anakin_local_appearance_swap_000000003",
            ],
        )

    def test_output_writer_reuses_only_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "prompt.txt"
            self.assertEqual(write_new_or_same(path, b"replace blue"), "created")
            self.assertEqual(write_new_or_same(path, b"replace blue"), "reused")
            with self.assertRaisesRegex(ValueError, "output collision"):
                write_new_or_same(path, b"replace red")

    def test_explicit_selection_uses_frozen_plan_order(self) -> None:
        rows = load_source_plan()
        selected = select_requested_candidates(
            rows, ["4dpoj4", "9my8d9"]
        )

        self.assertEqual(
            [row["sample_id"] for row in selected],
            ["9my8d9", "4dpoj4"],
        )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            select_requested_candidates(rows, ["9my8d9", "9my8d9"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            select_requested_candidates(rows, ["not-in-plan"])

    def test_raw_ingest_summary_is_self_consistent(self) -> None:
        summary = json.loads(
            (
                TASK_ROOT
                / "source_manifests"
                / "2026-09-20_raw_ingest_summary.json"
            ).read_text(encoding="utf-8")
        )
        categories = summary["category_counts"]

        self.assertTrue(summary["create_only"])
        self.assertEqual(summary["payload_object_count"], 557)
        self.assertEqual(summary["total_object_count"], 558)
        self.assertEqual(
            categories["rights_json"]
            + categories["trimmed_input_mp4"]
            + categories["edited_target_mp4"]
            + categories["static_source_and_provenance"],
            summary["payload_object_count"],
        )
        self.assertEqual(categories["raw_manifest"], 1)
        self.assertEqual(summary["verification"]["spot_check_result"], "PASS")


if __name__ == "__main__":
    unittest.main()
