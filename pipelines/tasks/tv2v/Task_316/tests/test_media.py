"""Deterministic media and atomic four-file sample tests."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import TaskSample, compute_sample_fingerprint, validate_sample, write_sample  # noqa: E402
from src.pipeline.config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT_CANDIDATE  # noqa: E402
from src.pipeline.media import encode_aligned_pair  # noqa: E402


COMMIT = "a" * 40


def _frames():
    for index in range(3):
        source = np.full((16, 16, 3), index * 30, dtype=np.uint8)
        target = source.copy()
        target[4:12, 4:12, 1] = 255
        yield source, target


def _metadata(sample_id):
    media = {"width": 16, "height": 16, "fps": 5.0, "num_frames": 3}
    value = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {
            "id": "Task_316",
            "name": "bimanual_object_mesh_contact_state_visualization",
            "modality": "v2v",
        },
        "source": {
            "dataset": "GigaHands",
            "split": "test",
            "sample_id": "p001-session-sequence-camera-window",
            "uri": "s3://example/release/member.mp4",
        },
        "media": {
            "input": {"file": "input_video.mp4", **media},
            "target": {"file": "target_video.mp4", **media},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": COMMIT,
        },
        "optional": {"source_frame_start": 0, "source_frame_stop_exclusive": 3},
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    return value


class MediaAndSampleTests(unittest.TestCase):
    def test_encoder_is_deterministic_and_sample_resume_is_strict(self):
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            first_input = root / "first-input.mp4"
            first_target = root / "first-target.mp4"
            second_input = root / "second-input.mp4"
            second_target = root / "second-target.mp4"
            self.assertEqual(
                encode_aligned_pair(
                    _frames(), first_input, first_target, width=16, height=16, fps=5.0
                ),
                3,
            )
            self.assertEqual(
                encode_aligned_pair(
                    _frames(), second_input, second_target, width=16, height=16, fps=5.0
                ),
                3,
            )
            self.assertEqual(
                hashlib.sha256(first_input.read_bytes()).digest(),
                hashlib.sha256(second_input.read_bytes()).digest(),
            )
            self.assertEqual(
                hashlib.sha256(first_target.read_bytes()).digest(),
                hashlib.sha256(second_target.read_bytes()).digest(),
            )

            sample_id = "Task_316_test_000000000"
            sample = TaskSample(
                sample_id,
                first_input,
                first_target,
                PROMPT_CANDIDATE,
                _metadata(sample_id),
            )
            destination, skipped = write_sample(sample, root / "output")
            self.assertFalse(skipped)
            self.assertEqual(validate_sample(destination, expected_commit=COMMIT), sample.metadata)
            self.assertTrue(write_sample(sample, root / "output")[1])

            changed = _metadata(sample_id)
            changed["optional"]["source_frame_stop_exclusive"] = 4
            changed["identity"]["sample_fingerprint"] = compute_sample_fingerprint(changed)
            with self.assertRaisesRegex(RuntimeError, "metadata collision"):
                write_sample(
                    TaskSample(
                        sample_id,
                        first_input,
                        first_target,
                        PROMPT_CANDIDATE,
                        changed,
                    ),
                    root / "output",
                )


if __name__ == "__main__":
    unittest.main()
