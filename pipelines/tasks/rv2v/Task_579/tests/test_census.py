import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_census import build


class CensusTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        with (source / "videovo.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_url", "file_path"])
            writer.writerows([["https://example.test/a", "000005000/000005000000.0.mp4"],
                              ["https://example.test/a", "000005000/000005000001.0.mp4"],
                              ["https://example.test/c", "000005000/000005000002.0.mp4"]])
        header = ["path", "start_frame", "end_frame", "fps", "mask_id", "caption"]
        rows = {
            "train": [["000005000000.0.mp4", 0, 120, 60, 2, "shorter time"],
                      ["000005000000.0.mp4", 0, 100, 25, 1, "longer time"],
                      ["000005000001.0.mp4", 0, 100, 25, 1, "duplicate URL"],
                      ["pexels_123.mp4", 0, 100, 25, 1, "excluded"]],
            "val": [["000005000000.0.mp4", 200, 300, 25, 1, "held out"]],
            "test": [["000005000002.0.mp4", 0, 100, 25, 1, "test"]],
        }
        for split, content in rows.items():
            with (source / f"pexels_videovo_{split}_dataset.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(content)
        (source / "repo-info.json").write_text(json.dumps({"siblings": []}))
        return source

    def test_duration_order_and_exclusive_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = build(self.fixture(root), root / "output")
            rows = [json.loads(x) for x in (root / "output/ranked-mothers.jsonl").read_text().splitlines()]
            self.assertEqual(result["ranked_mother_count"], 2)
            self.assertEqual(rows[0]["ranked_annotations"][0]["end_frame_exclusive"], 100)
            self.assertEqual(result["splits"]["train"]["metadata_min_seconds"], 2)
            self.assertEqual(result["admitted_count"], 0)

    def test_heldout_url_alias_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = build(self.fixture(root), root / "output")
            self.assertEqual(result["held_out_overlap_mothers"], 2)
            self.assertEqual(result["duplicate_url_flagged_train_mothers"], 2)

    def test_resume_is_identical_and_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root)
            result = build(source, root / "output")
            self.assertEqual(result, build(source, root / "output"))
            manifest = root / "output/ranked-mothers.jsonl"
            manifest.write_text("different content")
            with self.assertRaisesRegex(ValueError, "differs"):
                build(source, root / "output")
            self.assertEqual(manifest.read_text(), "different content")

    def test_missing_source_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root)
            train = source / "pexels_videovo_train_dataset.csv"
            train.write_text(train.read_text().replace("000005000001.0.mp4", "000005999999.0.mp4"))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                build(source, root / "output")


if __name__ == "__main__":
    unittest.main()
