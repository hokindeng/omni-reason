from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(ROOT))

from core.base import image_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    REFERENCE_HEIGHT,
    REFERENCE_VERSION,
    REFERENCE_WIDTH,
    status_for_rating,
)
from src.pipeline.reference_card import SCORE_ANCHORS, render_reference_card  # noqa: E402
from src.pipeline.source import load_inventory  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Task337RV2VTest(unittest.TestCase):
    def test_full_inventory_requires_bound_passing_privacy_and_qc(self) -> None:
        def digest(record: dict, key: str) -> str:
            payload = {name: value for name, value in record.items() if name != key}
            return hashlib.sha256(
                json.dumps(
                    payload, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()

        source_digest = "a" * 64
        files = {
            name: {
                "uri": f"s3://__OMNI_RV2V_BUCKET__/raw/episode/{name}",
                "version_id": "version-1",
                "bytes": 1,
                "sha256": source_digest,
            }
            for name in ("color.mp4", "metadata.json", "timestamps.npy")
        }
        candidate = {
            "episode_id": "task_0001_user_0001_scene_0001_cfg_0001",
            "rating": 9,
            "raw_prefix": "s3://__OMNI_RV2V_BUCKET__/raw/episode/",
            "license_partition": "RH20T-C",
            "license": "CC BY-SA 4.0",
            "split": "train",
            "split_group": "cfg_0001/task_0001/user_0001",
            "files": files,
            "privacy_audit": {
                "schema_version": "task337-privacy-screening/1",
                "decision": "pass",
                "method": "all-frame-yunet-face-plus-dense-2.5fps-qr-and-audio-stream-reject-v3",
                "face_model_sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                "screened_all_decoded_frames": True,
                "decoded_frame_count": 12,
                "face_hit_frame_count": 0,
                "qr_screened_frame_count": 2,
                "qr_hit_frame_count": 0,
                "audio_stream_present": False,
                "source_video_sha256": source_digest,
                "audit_id": "",
            },
            "source_qc": {
                "schema_version": "task337-source-qc/1",
                "decision": "pass",
                "rejection_reasons": [],
                "decoded_frame_count": 12,
                "timestamp_count": 12,
                "source_video_sha256": source_digest,
                "source_timestamps_sha256": source_digest,
                "source_metadata_sha256": source_digest,
                "audit_id": "",
            },
        }
        candidate["privacy_audit"]["audit_id"] = digest(
            candidate["privacy_audit"], "audit_id"
        )
        candidate["source_qc"]["audit_id"] = digest(
            candidate["source_qc"], "audit_id"
        )
        inventory = {
            "schema_version": "task337-source-inventory/2",
            "scope": "full",
            "license_partition": "RH20T-C",
            "split_counts": {"train": 1, "validation": 0, "test": 0},
            "candidates": [candidate],
        }
        inventory["inventory_sha256"] = digest(inventory, "inventory_sha256")
        with tempfile.TemporaryDirectory(prefix="task337-inventory-v2-") as name:
            path = Path(name) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            self.assertEqual(load_inventory(path)["candidates"][0]["rating"], 9)
            candidate["privacy_audit"]["audio_stream_present"] = True
            inventory["inventory_sha256"] = digest(inventory, "inventory_sha256")
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid privacy audit"):
                load_inventory(path)

    def test_rating_mapping(self) -> None:
        expected = {
            0: ("ROBOT FAILURE", None),
            1: ("TASK FAILURE", None),
            **{value: ("COMPLETED", value) for value in range(2, 10)},
        }
        self.assertEqual(
            {value: status_for_rating(value) for value in range(10)}, expected
        )
        for invalid in (-1, 10, None, "9", True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    status_for_rating(invalid)  # type: ignore[arg-type]

    def test_prompt_is_short_answer_free_reference_instruction(self) -> None:
        prompt = PROMPT_TEMPLATE.format(task_description="Place the object in the container")
        self.assertLess(len(prompt.split()), 90)
        self.assertIn("completion-quality rubric Reference", prompt)
        self.assertNotIn("upstream rating", prompt.lower())
        self.assertNotIn("BARELY COMPLETED", prompt)
        self.assertNotIn("EXCELLENT / EXEMPLARY", prompt)

    def test_reference_is_deterministic_complete_image(self) -> None:
        self.assertEqual(PIPELINE_VERSION, "1.3.0")
        self.assertEqual(REFERENCE_VERSION, "task337-completion-quality-rubric-v2-large-type")
        self.assertEqual(sorted(SCORE_ANCHORS), list(range(2, 10)))
        joined = " ".join(" ".join(value) for value in SCORE_ANCHORS.values())
        for phrase in (
            "near-failure",
            "substantial corrections",
            "unnecessary regrasp",
            "minor corrections",
            "stable, unambiguous final state",
            "Best-reference quality",
        ):
            self.assertIn(phrase, joined)
        with tempfile.TemporaryDirectory(prefix="task337-reference-test-") as name:
            first = Path(name) / "first.png"
            second = Path(name) / "second.png"
            render_reference_card(first)
            render_reference_card(second)
            self.assertEqual(sha256(first), sha256(second))
            self.assertEqual(
                image_metadata(first),
                {"width": REFERENCE_WIDTH, "height": REFERENCE_HEIGHT},
            )


if __name__ == "__main__":
    unittest.main()
