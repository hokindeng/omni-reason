from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from scripts.generate import task_tree_sha256  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    INPUT_HEIGHT,
    INPUT_WIDTH,
    REFERENCE_PATH,
    ROOT_ENTRIES,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)
from src.pipeline.media import read_reference_image, write_reference_image  # noqa: E402


class RV2VContractTests(unittest.TestCase):
    def test_generation_tree_identity_matches_workflow_bytes(self) -> None:
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        task_root = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
        workflow_bytes = subprocess.run(
            [
                "git",
                "-C",
                str(REPOSITORY_ROOT),
                "ls-tree",
                "-r",
                "--full-tree",
                "-z",
                commit,
                "--",
                task_root,
            ],
            check=True,
            capture_output=True,
        ).stdout
        self.assertEqual(
            task_tree_sha256(commit), hashlib.sha256(workflow_bytes).hexdigest()
        )

    def test_task_vendors_canonical_metadata_contract(self) -> None:
        canonical = REPOSITORY_ROOT / "reference" / "metadata_contract" / "core"
        for name in ("base.py", "__init__.py"):
            self.assertEqual(
                (TASK_ROOT / "core" / name).read_bytes(),
                (canonical / name).read_bytes(),
            )

    def test_reference_png_round_trip_is_lossless(self) -> None:
        rows, columns = np.indices((TARGET_HEIGHT, TARGET_WIDTH))
        frame = np.stack(
            (
                rows.astype(np.uint8),
                columns.astype(np.uint8),
                ((rows + columns) % 256).astype(np.uint8),
            ),
            axis=2,
        )
        with tempfile.TemporaryDirectory(prefix="task453-reference-test-") as directory:
            output = Path(directory) / "final_state.png"
            write_reference_image(output, frame)
            self.assertTrue(np.array_equal(read_reference_image(output), frame))

    def test_metadata_binds_one_final_state_reference(self) -> None:
        sample_id = "Task_453_lewm_pusht_goal_conditioned_video_rollout_000000080"
        reference_bytes = b"lossless-reference-fixture"
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {
                "id": "Task_453",
                "name": "lewm_pusht_goal_conditioned_video_rollout",
                "modality": "rv2v",
            },
            "source": {
                "dataset": "quentinll/lewm-pusht",
                "split": "train",
                "sample_id": "episode-80",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/source.h5.zst?versionId=frozen",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": INPUT_WIDTH,
                    "height": INPUT_HEIGHT,
                    "fps": 10,
                    "num_frames": 16,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": TARGET_WIDTH,
                    "height": TARGET_HEIGHT,
                    "fps": 10,
                    "num_frames": 25,
                },
            },
            "reference": {
                "directory": "reference",
                "assets": [
                    {
                        "path": REFERENCE_PATH,
                        "mime_type": "image/png",
                        "bytes": len(reference_bytes),
                        "sha256": hashlib.sha256(reference_bytes).hexdigest(),
                        "properties": {
                            "width": TARGET_WIDTH,
                            "height": TARGET_HEIGHT,
                        },
                    }
                ],
            },
            "pipeline": {
                "name": "lewm_pusht_goal_conditioned_video_rollout",
                "version": "0.3.1",
                "commit": "a" * 40,
            },
            "optional": {"goal_step": 40},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(metadata, sample_id=sample_id, expected_commit="a" * 40)
        self.assertEqual(set(ROOT_ENTRIES), {
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
            "reference",
        })

        changed = json.loads(json.dumps(metadata))
        changed["reference"]["assets"][0]["sha256"] = "f" * 64
        self.assertNotEqual(
            compute_sample_fingerprint(changed),
            metadata["identity"]["sample_fingerprint"],
        )


if __name__ == "__main__":
    unittest.main()
