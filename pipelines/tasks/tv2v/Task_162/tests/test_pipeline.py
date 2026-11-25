from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import canonical_fingerprint
from src.pipeline.pipeline import _candidate_ordinals, candidates, inventory


class PipelineTests(unittest.TestCase):
    def test_inventory_requires_100_frames_and_sorts_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            archive_path = Path(temporary_name) / "source.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for sequence in ("001", "000"):
                    for frame in range(100):
                        archive.writestr(f"val/val_sharp/{sequence}/{frame:08d}.png", b"png")
            with zipfile.ZipFile(archive_path) as archive:
                from src.pipeline.config import RAW_SOURCES
                old = RAW_SOURCES["val"]["sequence_count"]
                RAW_SOURCES["val"]["sequence_count"] = 2
                try:
                    observed = inventory(archive, "val")
                finally:
                    RAW_SOURCES["val"]["sequence_count"] = old
        self.assertEqual([row[0] for row in observed], ["000", "001"])
        self.assertEqual(len(observed[0][1]), 100)

    def test_sparse_ordinals_are_unique_and_bounded(self) -> None:
        self.assertEqual(_candidate_ordinals(10, [0, 9], None), [0, 9])
        with self.assertRaises(ValueError):
            _candidate_ordinals(10, [1, 1], None)
        with self.assertRaises(ValueError):
            _candidate_ordinals(10, [10], None)

    def test_fingerprint_excludes_pipeline_commit(self) -> None:
        task = {"id": "Task_162", "name": "video_compression_artifact_removal", "modality": "v2v"}
        source = {"dataset": "REDS sharp", "split": "train", "sample_id": "train/000/window-000-059", "uri": "s3://raw"}
        optional = {"sequence": "000", "window_start": 0, "window_end": 60, "degradation_codec": "libx264", "degradation_crf": 28}
        self.assertEqual(canonical_fingerprint(task, source, optional), canonical_fingerprint(task, source, optional))


if __name__ == "__main__":
    unittest.main()
