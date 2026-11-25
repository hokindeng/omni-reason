"""Tests for selected-window exact-version TartanAir resolution."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.pipeline.source import (
    POLICY_ALLOWED,
    SOURCE_TARTANAIR,
    ArchiveRecord,
    SceneArchiveResolver,
    SceneContent,
    SceneRecord,
    canonical_json,
)


class FakeS3:
    def __init__(self, payload: bytes, sha256: str) -> None:
        self.payload = payload
        self.sha256 = sha256
        self.get_calls = 0

    def head_object(self, **kwargs):
        return {
            "ContentLength": len(self.payload),
            "VersionId": kwargs["VersionId"],
            "ETag": '"zip-etag"',
            "ServerSideEncryption": "AES256",
            "ContentType": "application/zip",
            "Metadata": {"sha256": self.sha256},
        }

    def get_object(self, **kwargs):
        self.get_calls += 1
        start, stop = (
            int(value)
            for value in kwargs["Range"].removeprefix("bytes=").split("-")
        )
        payload = self.payload[start : stop + 1]
        return {
            "Body": io.BytesIO(payload),
            "ContentRange": f"bytes {start}-{stop}/{len(self.payload)}",
            "ContentLength": len(payload),
            "VersionId": kwargs["VersionId"],
            "ETag": '"zip-etag"',
        }


class TartanAirRangeResolverTest(unittest.TestCase):
    def test_only_frozen_window_is_materialized_and_reverified(self) -> None:
        logical_id = "Env/Data_easy/P000/lcam_front"
        scene_root = "Env/Data_easy/P000"
        pose = ("0 0 0 0 0 0 1\n" * 60).encode("utf-8")
        relative_paths = tuple(
            f"image_lcam_front/{index:06d}_lcam_front.png"
            for index in range(60)
        )
        frames = tuple(f"frame-{index}".encode("ascii") for index in range(60))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as bundle:
            bundle.writestr(f"{scene_root}/pose_lcam_front.txt", pose)
            for relative, payload in zip(relative_paths, frames):
                bundle.writestr(f"{scene_root}/{relative}", payload)
        archive_payload = buffer.getvalue()
        archive_sha256 = hashlib.sha256(archive_payload).hexdigest()
        content_hasher = hashlib.sha256()
        for relative, payload in zip(relative_paths, frames):
            encoded = relative.encode("utf-8")
            content_hasher.update(len(encoded).to_bytes(4, "big"))
            content_hasher.update(encoded)
            content_hasher.update(len(payload).to_bytes(8, "big"))
            content_hasher.update(payload)
        client = FakeS3(archive_payload, archive_sha256)
        archive = ArchiveRecord(
            uri="s3://bucket/key.zip",
            version_id="version",
            bytes=len(archive_payload),
            sha256=archive_sha256,
            relative_path=Path("key.zip"),
        )
        content = SceneContent(
            scene_root=Path(scene_root),
            transforms_path=Path("pose_lcam_front.txt"),
            transforms_sha256=hashlib.sha256(pose).hexdigest(),
            image_directory=Path("image_lcam_front"),
            image_width=640,
            image_height=640,
            source_frame_count=60,
            window_start=0,
            window_frame_count=60,
            selected_frame_paths_sha256=hashlib.sha256(
                canonical_json(relative_paths).encode("utf-8")
            ).hexdigest(),
            selected_frame_content_sha256=content_hasher.hexdigest(),
            pose_format="tartanair",
            pose_conversion="tartanair",
            camera_name="lcam_front",
        )
        record = SceneRecord(
            ordinal=0,
            batch="Data_easy",
            scene_hash="0" * 64,
            split="train",
            archive=archive,
            content=content,
            source_family=SOURCE_TARTANAIR,
            logical_id=logical_id,
            group_id="Env",
            policy_status=POLICY_ALLOWED,
            dataset="TartanAir V2",
        )
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            resolver = SceneArchiveResolver(
                base / "raw", base / "cache", s3_client=client
            )
            resolved = resolver.resolve_scene_root(record)
            images = sorted((resolved / "image_lcam_front").iterdir())
            self.assertEqual(len(images), 60)
            first_call_count = client.get_calls
            self.assertGreater(first_call_count, 0)
            self.assertEqual(resolver.resolve_scene_root(record), resolved)
            self.assertEqual(client.get_calls, first_call_count)
            images[0].write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "content has drifted"):
                resolver.resolve_scene_root(record)


if __name__ == "__main__":
    unittest.main()
