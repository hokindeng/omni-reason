"""Tests for exact-version S3 ranged reads."""

from __future__ import annotations

import io
import unittest

from src.pipeline.s3_range import S3RangeReader, probe_s3_object


class FakeS3:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def head_object(self, **kwargs):
        return {
            "ContentLength": len(self.payload),
            "VersionId": kwargs["VersionId"],
            "ETag": '"fixed-etag"',
        }

    def get_object(self, **kwargs):
        self.calls += 1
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
            "ETag": '"fixed-etag"',
        }


class S3RangeReaderTest(unittest.TestCase):
    def test_exact_version_reads_reuse_cached_blocks(self) -> None:
        payload = bytes(range(256)) * 1024
        client = FakeS3(payload)
        identity = probe_s3_object(
            client,
            bucket="bucket",
            key="key",
            version_id="version",
            expected_size=len(payload),
        )
        reader = S3RangeReader(
            client, identity, block_size=64 * 1024, cache_blocks=2
        )
        try:
            reader.seek(100)
            self.assertEqual(reader.read(20), payload[100:120])
            reader.seek(200)
            self.assertEqual(reader.read(30), payload[200:230])
            self.assertEqual(client.calls, 1)
            self.assertEqual(reader.request_count, 1)
            self.assertEqual(reader.bytes_downloaded, 64 * 1024)
        finally:
            reader.close()

    def test_probe_rejects_version_drift(self) -> None:
        class Drifted(FakeS3):
            def head_object(self, **kwargs):
                value = super().head_object(**kwargs)
                value["VersionId"] = "other"
                return value

        with self.assertRaisesRegex(OSError, "different object version"):
            probe_s3_object(
                Drifted(b"x"),
                bucket="bucket",
                key="key",
                version_id="version",
            )


if __name__ == "__main__":
    unittest.main()
