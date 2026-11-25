"""Migration regressions; temporary fixtures are not generated dataset evidence."""
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from core.base import compute_sample_fingerprint, validate_sample_directory
from core.runtime import resolve_clean_commit
from src.pipeline import pipeline as p
from src.pipeline.renderer import render, reference_bytes, legend, PALETTE
from src.pipeline.s3_sink import parse_destination
from src.pipeline.selection import select_review

COMMIT = "1" * 40  # unit-test identity only
WINDOW = {
    "sample_id": "Task_488_urban_traffic_flow_nowcasting_000000000",
    "city": "BERLIN", "date": "2019-01-02", "start_frame": 0,
    "source_release": 2021, "split": "test",
    "source_uri": "s3://unit-test/raw", "source_version_id": "unit-test",
    "source_sha256": "2" * 64, "input_range": [0, 12], "target_range": [12, 24],
}

class MigrationTests(unittest.TestCase):
    def test_fixed_legend_and_direction_semantics(self):
        self.assertEqual(reference_bytes(), reference_bytes())
        with Image.open(io.BytesIO(reference_bytes())) as image:
            self.assertEqual(image.size, (1744, 132))
            np.testing.assert_array_equal(np.asarray(image), legend())
        frame = np.zeros((495, 436, 8), np.uint8)
        frame[0, 0] = [255, 0, 255, 32, 255, 64, 255, 96]
        image = render(frame)
        self.assertEqual(image.shape, (1980, 1744, 3))
        for row, col, index in [(0, 2, 0), (2, 2, 1), (2, 0, 2), (0, 0, 3)]:
            np.testing.assert_array_equal(image[row:row+2, col:col+2],
                np.broadcast_to(PALETTE[index].astype(np.uint8), (2, 2, 3)))
        self.assertFalse(image[4:].any())

    def test_reference_changes_identity_commit_does_not(self):
        m = p.metadata(WINDOW, COMMIT)
        n = copy.deepcopy(m)
        n["reference"]["assets"][0]["sha256"] = "3" * 64
        self.assertNotEqual(compute_sample_fingerprint(m), compute_sample_fingerprint(n))
        n = copy.deepcopy(m)
        n["pipeline"]["commit"] = "4" * 40
        self.assertEqual(compute_sample_fingerprint(m), compute_sample_fingerprint(n))
        self.assertEqual(m["task"]["modality"], "rv2v")
        self.assertEqual(m["schema_version"], "1.0")

    def test_five_part_resume_and_reference_tamper_fail_closed(self):
        def fake_encode(path, frames):
            Path(path).write_bytes(b"unit-test placeholder; not a playable video")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(p, "frames", return_value=np.zeros((24, 1), np.uint8)), \
                 patch.object(p, "encode", side_effect=fake_encode), \
                 patch.object(p, "audit_video", return_value={"unit_test_only": True}):
                first = p.generate(WINDOW, root, COMMIT)
                directory = root / WINDOW["sample_id"]
                before = {f: (directory / f).read_bytes() for f in p.FILES}
                with patch.object(p, "encode", side_effect=AssertionError("resume re-encoded")):
                    second = p.generate(WINDOW, root, COMMIT)
                self.assertEqual(first["action"], "created")
                self.assertEqual(second["action"], "verified-existing")
                self.assertEqual(validate_sample_directory(directory, expected_commit=COMMIT)["payload_object_count"], 5)
                self.assertEqual(before, {f: (directory / f).read_bytes() for f in p.FILES})
                ref = directory / "reference/traffic_legend.png"
                ref.write_bytes(ref.read_bytes() + b"tamper")
                with self.assertRaises(ValueError):
                    p.generate(WINDOW, root, COMMIT)

    def test_atomic_publication_does_not_replace_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            src, dest = Path(temp)/"src", Path(temp)/"dest"
            src.mkdir(); dest.mkdir()
            with self.assertRaises(OSError):
                p.publish_directory(src, dest)
            self.assertTrue(src.exists())
            self.assertTrue(dest.exists())

    def test_first_n_and_destination_boundaries(self):
        windows = list(range(20))
        self.assertEqual(p.select_windows(windows, 5), list(range(5)))
        self.assertEqual(p.select_windows(windows, 5), p.select_windows(windows, 5))
        with self.assertRaises(ValueError):
            p.select_windows(windows, ordinals=[1, 1])
        with self.assertRaises(ValueError):
            parse_destination("s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_488_urban_traffic_flow_nowcasting/")
        self.assertEqual(parse_destination("s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_488_urban_traffic_flow_nowcasting/")[0], "__OMNI_RV2V_BUCKET__")

    def test_clean_commit_guard_rejects_untracked_changes(self):
        import subprocess
        result = subprocess.CompletedProcess([], 0, stdout="?? untracked.py\n")
        with patch("core.runtime.subprocess.run", return_value=result):
            with self.assertRaisesRegex(ValueError, "clean worktree"):
                resolve_clean_commit(Path("/unit-test"))

if __name__ == "__main__":
    unittest.main()
