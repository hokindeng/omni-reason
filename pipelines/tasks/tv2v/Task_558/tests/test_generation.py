"""End-to-end checks of the shared Validation/Full generation entry point."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from full_pipeline import FILES, generate, load_sources, sample_id, select, candidates  # noqa: E402


COMMIT = "a" * 40
CONDITIONS = ["CA", "CS", "HA", "HS", "KA", "KS", "PA", "PS", "TA", "TS"]


def source_fixture(root: Path) -> tuple[Path, Path, Path]:
    archive_dir = root / "archives"
    archive_dir.mkdir()
    name = "01_example.zip"
    archive_path = archive_dir / name
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for index in range(30):
            frame = np.full((48, 64, 3), 50 + index, dtype=np.uint8)
            frame[5:42, 5:58] = (20 + index, 80, 150)
            ok, encoded = cv2.imencode(".tif", frame)
            assert ok
            stem = f"{index:04d}"
            archive.writestr(f"01_example/images/CA/{stem}.tif", encoded.tobytes())
            archive.writestr(f"01_example/ground_truth/CA/{stem}.json",
                             json.dumps({"quad": [[5, 5], [57, 5], [57, 41], [5, 41]]}))
    prefix = "s3://__OMNI_TV2V_BUCKET__/raw/test-task558/"
    catalog_archives = []
    inventory_archives = []
    for number in range(1, 51):
        archive_name = name if number == 1 else f"{number:02d}_placeholder.zip"
        source_url = f"ftp://example.invalid/{archive_name}"
        catalog_archives.append({"document_index": number, "archive_name": archive_name,
                                 "source_url": source_url})
        inventory_archives.append({"document_index": number, "archive_name": archive_name,
                                   "source_url": source_url, "s3_uri": prefix + archive_name,
                                   "version_id": "synthetic-version", "bytes": archive_path.stat().st_size,
                                   "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()})
    catalog = root / "catalog.json"
    inventory = root / "inventory.json"
    catalog.write_text(json.dumps({"schema_version": "task558-midv500-source-catalog/1",
                                   "archives": catalog_archives, "conditions": CONDITIONS,
                                   "frames_per_condition": 30}), encoding="utf-8")
    inventory.write_text(json.dumps({"schema_version": "task558-midv500-source-inventory/1",
                                     "archives": inventory_archives, "conditions": CONDITIONS,
                                     "frames_per_condition": 30, "expected_sample_count": 500,
                                     "raw_prefix": prefix}), encoding="utf-8")
    return catalog, inventory, archive_dir


class GenerationTest(unittest.TestCase):
    def test_full_scope_validation_sample_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog, inventory, archive_dir = source_fixture(root)
            sources = load_sources(catalog, inventory)
            all_candidates = candidates(sources)
            self.assertEqual(len(all_candidates), 500)
            self.assertEqual([item["ordinal"] for item in select(all_candidates, "1,500", None)], [1, 500])
            self.assertEqual(sample_id(1), "Task_558_mobile_document_video_perspective_rectification_000000001")
            output = root / "out"
            options = {"catalog": catalog, "inventory_path": inventory, "output_root": output,
                       "cache_dir": root / "cache", "archive_dir": archive_dir, "commit": COMMIT,
                       "indices": "1", "first_n": None}
            report = generate(**options, resume=False)
            self.assertEqual(report["candidate_count"], 500)
            self.assertEqual(report["selected_ordinals"], [1])
            sample = output / sample_id(1)
            self.assertEqual({path.name for path in sample.iterdir()}, FILES)
            record = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(record["schema_version"], "1.2")
            self.assertEqual(record["source"]["uri"],
                             "s3://__OMNI_TV2V_BUCKET__/raw/test-task558/01_example.zip?versionId=synthetic-version")
            self.assertEqual(record["pipeline"]["commit"], COMMIT)
            for role in ("input", "target"):
                capture = cv2.VideoCapture(str(sample / f"{role}_video.mp4"))
                try:
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 30)
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 512)
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 384)
                finally:
                    capture.release()
            with self.assertRaises(FileExistsError):
                generate(**options, resume=False)
            resumed = generate(**options, resume=True)
            self.assertEqual(resumed["resumed_sample_ids"], [sample_id(1)])
            self.assertEqual(resumed["payload_sha256"], report["payload_sha256"])
            (sample / "prompt.txt").write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate(**options, resume=True)

    def test_partial_inventory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog, inventory, _ = source_fixture(root)
            payload = json.loads(inventory.read_text(encoding="utf-8"))
            payload["archives"].pop()
            inventory.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "all 50"):
                load_sources(catalog, inventory)


if __name__ == "__main__":
    unittest.main()
