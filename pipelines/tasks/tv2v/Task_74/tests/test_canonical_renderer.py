from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.canonical_renderer import load_manifest, metadata


class CanonicalRendererTest(unittest.TestCase):
    def row(self) -> dict:
        return {
            "clip_uid": "t74c_example",
            "split": "validation",
            "accepted_collection": "official",
            "qc_status": "technical_accepted",
            "source": {"dataset": "Quick-Sky-Time"},
            "media": {
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_74_timelapse_prediction/example.mp4",
                "size_bytes": 1,
                "sha256": "a" * 64,
                "fps": 10,
                "num_frames": 60,
            },
        }

    def test_manifest_order_is_preserved(self) -> None:
        rows = [self.row(), {**self.row(), "clip_uid": "t74c_second"}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            self.assertEqual(
                [row["clip_uid"] for row in load_manifest(path)],
                ["t74c_example", "t74c_second"],
            )

    def test_metadata_1_2_commit_and_fingerprint(self) -> None:
        media = {"width": 640, "height": 360, "fps": 10.0, "num_frames": 12}
        value = metadata(
            self.row(),
            "Task_74_timelapse_prediction_000000000",
            "b" * 40,
            media,
            {**media, "num_frames": 48},
        )
        self.assertEqual(value["schema_version"], "1.2")
        self.assertEqual(value["pipeline"]["commit"], "b" * 40)
        identity = {
            key: value[key] for key in ("task", "source", "optional")
        }
        expected = hashlib.sha256(
            json.dumps(
                identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(value["identity"]["sample_fingerprint"], expected)

    def test_duplicate_manifest_identity_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.jsonl"
            row = json.dumps(self.row())
            path.write_text(f"{row}\n{row}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_manifest(path)

    def test_canonical_index_identity_rule(self) -> None:
        self.assertEqual(
            f"Task_74_timelapse_prediction_{742:09d}",
            "Task_74_timelapse_prediction_000000742",
        )


if __name__ == "__main__":
    unittest.main()
