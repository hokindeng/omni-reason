"""Tests for resumable and receipt-bound TartanAir Raw ingestion."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.pipeline.http_range import HTTPObjectIdentity
from src.pipeline.tartanair_ingest import (
    build_raw_receipt,
    download_verified_source,
    hash_file,
)
from src.pipeline.tartanair_remote import ManifestArchive


class FakeResponse:
    def __init__(self, payload: bytes, start: int, etag: str) -> None:
        self.payload = payload
        self.status_code = 206
        self.headers = {
            "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
            "ETag": f'"{etag}"',
        }

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        yield self.payload[self.start :]

    @property
    def start(self) -> int:
        return int(self.headers["Content-Range"].split()[1].split("-")[0])

    def close(self) -> None:
        return None


class FakeSession:
    def __init__(self, payload: bytes, etag: str) -> None:
        self.payload = payload
        self.etag = etag
        self.headers = None
        self.closed = False

    def get(self, url: str, **kwargs):
        self.headers = kwargs["headers"]
        start = int(self.headers["Range"].split("=")[1].split("-")[0])
        return FakeResponse(self.payload, start, self.etag)

    def close(self) -> None:
        self.closed = True


class TartanAirIngestTest(unittest.TestCase):
    def archive(self, payload: bytes) -> ManifestArchive:
        return ManifestArchive(
            line_number=9,
            row=f"Demo/Data_easy/image_lcam_front.zip {len(payload) / 1e9:.9f} G",
            official_path="Demo/Data_easy/image_lcam_front.zip",
            declared_bytes=len(payload),
            environment="Demo",
            difficulty="Data_easy",
        )

    def test_resumable_download_is_hash_and_etag_bound(self) -> None:
        payload = b"task305-source-bytes"
        etag = hashlib.md5(payload, usedforsecurity=False).hexdigest()
        identity = HTTPObjectIdentity(
            url="https://example.invalid/source.zip",
            size=len(payload),
            etag=etag,
            last_modified="fixed",
        )
        session = FakeSession(payload, etag)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.zip"
            destination.write_bytes(payload[:5])
            digest, disposition = download_verified_source(
                self.archive(payload),
                identity,
                destination,
                session=session,
            )
            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
            self.assertEqual(disposition, "resumed")
            self.assertEqual(session.headers["Range"], f"bytes=5-{len(payload) - 1}")
            self.assertFalse(session.closed)

    def test_hash_file_returns_both_digests(self) -> None:
        payload = b"abc"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value"
            path.write_bytes(payload)
            size, sha256, md5 = hash_file(path)
        self.assertEqual(size, 3)
        self.assertEqual(sha256, hashlib.sha256(payload).hexdigest())
        self.assertEqual(md5, hashlib.md5(payload, usedforsecurity=False).hexdigest())

    def test_receipt_matches_existing_strict_parser(self) -> None:
        payload = b"x"
        receipt = build_raw_receipt(
            self.archive(payload),
            version_id="version-1",
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["archive"]["bytes"], 1)


if __name__ == "__main__":
    unittest.main()
