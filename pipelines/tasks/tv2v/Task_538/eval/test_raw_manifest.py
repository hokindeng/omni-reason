from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "task538_build_raw_manifest", TASK_ROOT / "scripts" / "build_raw_manifest.py"
)
assert SPEC and SPEC.loader
MANIFEST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MANIFEST)


class Task538RawManifestTests(unittest.TestCase):
    def test_manifest_binds_population_and_source_digest(self) -> None:
        payload = b"archive-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        census = {
            "schema": "task538-gate-a-source-census/2",
            "complete_archive_population": True,
            "source_archives": [{"path": "Env/Data_easy/image_lcam_front.zip", "bytes": len(payload), "sha256": digest}],
            "census_digest": "source-digest",
        }
        archives = [{
            "path": "Env/Data_easy/image_lcam_front.zip",
            "uri": "s3://bucket/prefix/Env/Data_easy/image_lcam_front.zip",
            "version_id": "version-1",
            "bytes": len(payload),
            "sha256": digest,
        }]
        manifest = MANIFEST.build_manifest(
            census=census,
            archives=archives,
            s3_prefix="s3://bucket/prefix",
            raw_ingest_revision="ingest-1",
        )
        self.assertEqual(manifest["schema"], "task538-full-raw-manifest/1")
        self.assertEqual(manifest["upstream"]["source_census_digest"], "source-digest")
        expected = MANIFEST.canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_digest"})
        self.assertEqual(manifest["manifest_digest"], expected)

    def test_local_archive_is_hash_and_size_verified(self) -> None:
        payload = b"archive-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "Env" / "Data_easy" / "image_lcam_front.zip"
            path.parent.mkdir(parents=True)
            path.write_bytes(payload)
            original = MANIFEST.head_object
            MANIFEST.head_object = lambda **_: {"VersionId": "version-1", "ContentLength": len(payload)}
            try:
                result = MANIFEST.inspect_archive(
                    {"path": "Env/Data_easy/image_lcam_front.zip", "bytes": len(payload), "sha256": digest},
                    raw_root=root, bucket="bucket", prefix="prefix", profile=None, region=None,
                )
            finally:
                MANIFEST.head_object = original
        self.assertEqual(result["version_id"], "version-1")
        self.assertEqual(result["sha256"], digest)


if __name__ == "__main__":
    unittest.main()
