"""Synthetic reconciliation tests for the Task 316 RGB archive census."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "aggregate_rgb_census.py"
SPEC = importlib.util.spec_from_file_location("aggregate_rgb_census", SCRIPT_PATH)
AGGREGATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AGGREGATE)


def write_archive(census_dir, index, rows):
    members_path = census_dir / f"multiview_rgb_vids{index}.members.tsv"
    with members_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["archive_index", "name", "size", "type", "mtime"])
        for name, size, member_type in rows:
            writer.writerow([index, name, size, member_type, 1])
    type_counts = {}
    for member_type in ("dir", "file", "other"):
        count = sum(row[2] == member_type for row in rows)
        if count:
            type_counts[member_type] = count
    summary = {
        "schema": AGGREGATE.ARCHIVE_SCHEMA,
        "archive_index": index,
        "url": f"https://example.test/multiview_rgb_vids{index}.tar.gz",
        "expected_bytes": index + 1,
        "observed_bytes": index + 1,
        "sha256": f"{index:064x}",
        "member_count": len(rows),
        "member_payload_bytes": sum(row[1] for row in rows),
        "type_counts": type_counts,
    }
    (census_dir / f"multiview_rgb_vids{index}.summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )


class RgbAggregateTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.census = self.root / "census"
        self.output = self.root / "output"
        self.census.mkdir()
        write_archive(
            self.census,
            0,
            [("scene/video.mp4", 20, "file"), ("scene/video.txt", 2, "file")],
        )
        for index in range(1, AGGREGATE.ARCHIVE_COUNT):
            write_archive(self.census, index, [(f"audit/{index}.txt", index, "file")])

        cameras = [f"brics-odroid-{index:03d}_cam0" for index in range(1, 52)]
        self.mapping = self.root / "mapping.csv"
        with self.mapping.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["scene", "sequence", *cameras])
            writer.writerow(["scene", 1, "video.mp4", *([""] * 50)])
        self.structural = self.root / "structural.json"
        self.structural.write_text(
            json.dumps([{"session": "scene", "sequence": 1, "exclusion_reasons": []}]),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def run_main(self):
        argv = [
            str(SCRIPT_PATH),
            "--census-dir",
            str(self.census),
            "--mapping-csv",
            str(self.mapping),
            "--structural-records",
            str(self.structural),
            "--output-dir",
            str(self.output),
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            AGGREGATE.main()

    def test_reconciles_exact_member_and_refuses_overwrite(self):
        self.run_main()
        summary = json.loads((self.output / "rgb_census_summary.json").read_text())
        records = json.loads((self.output / "rgb_census_records.json").read_text())
        self.assertEqual(summary["archive_count"], 10)
        self.assertEqual(summary["missing_expected_mp4_count"], 0)
        self.assertEqual(summary["missing_expected_sidecar_count"], 0)
        self.assertEqual(summary["duplicate_mapping_reference_count"], 0)
        self.assertEqual(summary["object_track_units_rgb_structurally_intersecting"], 1)
        self.assertEqual(records[0]["rgb_members"][0]["member"], "scene/video.mp4")
        self.assertEqual(records[0]["rgb_members"][0]["sidecar_member"], "scene/video.txt")
        with self.assertRaises(FileExistsError):
            self.run_main()

    def test_rejects_summary_member_count_mismatch(self):
        summary_path = self.census / "multiview_rgb_vids3.summary.json"
        summary = json.loads(summary_path.read_text())
        summary["member_count"] += 1
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "member-count mismatch"):
            AGGREGATE.load_members(self.census)

    def test_excludes_mapping_when_its_video_has_no_sidecar(self):
        write_archive(self.census, 0, [("scene/video.mp4", 20, "file")])
        self.run_main()
        summary = json.loads((self.output / "rgb_census_summary.json").read_text())
        records = json.loads((self.output / "rgb_census_records.json").read_text())
        self.assertEqual(summary["missing_expected_sidecar_count"], 1)
        self.assertEqual(summary["object_track_units_rgb_structurally_intersecting"], 0)
        self.assertEqual(records[0]["mapped_rgb_member_without_sidecar_count"], 1)
        self.assertIn(
            "no_mapped_rgb_member_with_sidecar_in_release",
            records[0]["exclusion_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
