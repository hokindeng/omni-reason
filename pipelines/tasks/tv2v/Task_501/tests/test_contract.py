from __future__ import annotations

import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.acquisition import canonical_bytes, sha256_bytes  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_RAW_PAYLOAD_BYTES,
    RAW_PREFIX,
    SOURCE_REVISION,
    SOURCE_TREE_SHA,
)
from src.pipeline.media import MediaProbe, frame_at  # noqa: E402
from src.pipeline.pipeline import candidate_windows  # noqa: E402
from src.pipeline.source import Candidate, candidates_from_manifest, select_candidates, validate_manifest  # noqa: E402


def _record(label: str, index: int) -> dict:
    name = f"{index:05d}.mp4"
    digest = f"{index + (0 if label == 'negative' else 750):064x}"[-64:]
    return {
        "label": label,
        "file_name": name,
        "time_of_event_seconds": 20.0 if label == "positive" else None,
        "annotation": {
            "file_name": name,
            "time_of_event": "20.0" if label == "positive" else "",
            "time_of_alert": "", "light_conditions": "daylight",
            "weather": "clear", "scene": "urban", "time_to_accident": "",
        },
        "upstream_path": f"train/{label}/{name}",
        "upstream_git_oid": "a" * 40,
        "upstream_lfs_oid": digest,
        "key": f"{RAW_PREFIX}train/{label}/{name}",
        "version_id": f"version-{label}-{index}",
        "bytes": 1,
        "sha256": digest,
    }


def _manifest() -> dict:
    videos = [_record("negative", index) for index in range(750)]
    videos += [_record("positive", index) for index in range(750)]
    documents = [
        {"upstream_path": name, "source_url": "https://example.invalid", "key": f"{RAW_PREFIX}{name}",
         "version_id": f"doc-{index}", "bytes": 1, "sha256": f"{2000 + index:064x}"}
        for index, name in enumerate(("LICENSE", "README.md", "train/negative/metadata.csv", "train/positive/metadata.csv"))
    ]
    unsigned = {
        "schema_version": "task501-raw-source-manifest/1",
        "task": {"id": "Task_501", "name": "nexar_dashcam_pre_event_continuation"},
        "source": {"dataset": "Nexar Collision Prediction", "dataset_repository": "nexar-ai/nexar_collision_prediction",
                   "official_url": "https://example.invalid", "revision": SOURCE_REVISION, "tree_sha": SOURCE_TREE_SHA, "split": "train"},
        "rights": {}, "privacy": {},
        "counts": {"positive_videos": 750, "negative_videos": 750, "candidate_videos": 1500,
                   "document_objects": 4, "raw_payload_objects": 1504, "raw_payload_bytes": EXPECTED_RAW_PAYLOAD_BYTES},
        "ordering": "ascending (label, file_name), with labels negative then positive",
        "documents": documents, "videos": videos,
    }
    return {**unsigned, "manifest_digest_sha256": sha256_bytes(canonical_bytes(unsigned))}


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = _manifest()

    def test_manifest_and_candidate_order(self) -> None:
        digest = self.manifest["manifest_digest_sha256"]
        validate_manifest(self.manifest, expected_digest=digest)
        candidates = candidates_from_manifest(self.manifest)
        self.assertEqual(len(candidates), 1500)
        self.assertEqual(candidates[0].source_sample_id, "negative/00000.mp4")
        self.assertEqual(candidates[749].source_sample_id, "negative/00749.mp4")
        self.assertEqual(candidates[750].source_sample_id, "positive/00000.mp4")
        self.assertEqual(candidates[-1].sample_id, "Task_501_nexar_dashcam_pre_event_continuation_001499")

    def test_first_n_and_selectors_are_stable(self) -> None:
        candidates = candidates_from_manifest(self.manifest)
        self.assertEqual([item.ordinal for item in select_candidates(candidates, num_samples=3)], [0, 1, 2])
        self.assertEqual([item.ordinal for item in select_candidates(candidates, selectors=[1499, 0])], [1499, 0])
        with self.assertRaises(ValueError):
            select_candidates(candidates, selectors=[0, 0])

    def test_exact_window_contract(self) -> None:
        source = MediaProbe(1280, 720, 30.0, 1200, 40.0, "h264", "yuv420p", False, 30, 1)
        negative = candidates_from_manifest(self.manifest)[0]
        positive = candidates_from_manifest(self.manifest)[750]
        self.assertEqual(candidate_windows(negative, source)[:3], (1110, 1170, 1200))
        self.assertEqual(candidate_windows(positive, source)[:3], (510, 570, 600))
        self.assertEqual(frame_at(1.5, rate_numerator=30000, rate_denominator=1001), 45)

    def test_positive_event_outside_source_fails(self) -> None:
        record = _record("positive", 0)
        candidate = Candidate(0, "positive", "00000.mp4", 50.0, record["annotation"], record)
        source = MediaProbe(1280, 720, 30.0, 1200, 40.0, "h264", "yuv420p", False, 30, 1)
        with self.assertRaises(ValueError):
            candidate_windows(candidate, source)


if __name__ == "__main__":
    unittest.main()
