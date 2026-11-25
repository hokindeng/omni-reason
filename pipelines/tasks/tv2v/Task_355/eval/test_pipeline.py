from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.artifacts import TaskSample, canonical_fingerprint, write_sample  # noqa: E402
from pipeline.pipeline import Task355Pipeline  # noqa: E402


class PipelineTests(unittest.TestCase):
    def test_writer_emits_exact_v2v_four_file_metadata_1_2_sample(self) -> None:
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            source = root / "source.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for value in (32, 96):
                writer.write(np.full((120, 160, 3), value, dtype=np.uint8))
            writer.release()
            sample_id = "Task_355_reference_guided_isolated_sign_word_caption_overlay_000000000"
            optional = {"display_label": "EVERY"}
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {
                    "id": "Task_355",
                    "name": "reference_guided_isolated_sign_word_caption_overlay",
                    "modality": "v2v",
                },
                "source": {
                    "dataset": "Georgia Tech PopSign ASL v1.0",
                    "split": "game/train",
                    "sample_id": "every/example.mp4",
                    "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_355_popsign_v1_0/example",
                },
                "media": {
                    "input": {
                        "file": "input_video.mp4",
                        "width": 160,
                        "height": 120,
                        "fps": 5.0,
                        "num_frames": 2,
                    },
                    "target": {
                        "file": "target_video.mp4",
                        "width": 160,
                        "height": 120,
                        "fps": 5.0,
                        "num_frames": 2,
                    },
                },
                "pipeline": {
                    "name": "task355-popsign-word-caption-overlay",
                    "version": "0.2.0",
                    "commit": commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, source, source, "Prompt with 'EVERY'", metadata),
                root / "output",
            )
            self.assertFalse(skipped)
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            observed = json.loads((destination / "metadata.json").read_text())
            self.assertEqual(observed["schema_version"], "1.2")
            self.assertEqual(observed["task"]["modality"], "v2v")
            self.assertNotIn("reference", observed)

    def test_workers_are_bounded(self) -> None:
        pipeline = Task355Pipeline.__new__(Task355Pipeline)
        for invalid in (0, 9, True):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "workers"):
                pipeline.run([0], workers=invalid)

    def test_duplicate_ordinals_fail_before_source_access(self) -> None:
        pipeline = Task355Pipeline.__new__(Task355Pipeline)
        with self.assertRaisesRegex(ValueError, "non-empty unique"):
            pipeline.run([1, 1])


if __name__ == "__main__":
    unittest.main()
