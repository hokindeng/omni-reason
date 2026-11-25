from __future__ import annotations

import io
import re
import sys
import unittest
import zipfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.http_range import (
    HTTPObjectIdentity,
    HTTPRangeReader,
    probe_http_object,
)


class FakeResponse:
    def __init__(self, payload=b"", *, status=200, headers=None, url="https://source"):
        self.content = payload
        self.status_code = status
        self.headers = headers or {}
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.get_calls = []
        self.closed = False

    def head(self, url, **kwargs):
        return FakeResponse(
            headers={
                "Content-Length": str(len(self.payload)),
                "Accept-Ranges": "bytes",
                "ETag": '"fixture-etag"',
                "Last-Modified": "now",
                "X-Static-Large-Object": "True",
            },
            url=url,
        )

    def get(self, url, *, headers, **kwargs):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"])
        if match is None:
            raise AssertionError("invalid range")
        start, stop = (int(value) for value in match.groups())
        self.get_calls.append((start, stop))
        return FakeResponse(
            self.payload[start : stop + 1],
            status=206,
            headers={
                "Content-Range": f"bytes {start}-{stop}/{len(self.payload)}",
                "ETag": '"fixture-etag"',
            },
            url=url,
        )

    def close(self):
        self.closed = True


class HTTPRangeReaderTest(unittest.TestCase):
    def test_probe_binds_size_range_and_etag(self):
        session = FakeSession(b"x" * 100)
        identity = probe_http_object(
            "https://source", expected_size=100, session=session
        )
        self.assertEqual(identity.size, 100)
        self.assertEqual(identity.etag, "fixture-etag")
        self.assertTrue(identity.static_large_object)
        self.assertFalse(session.closed)

    def test_seekable_reads_reuse_cached_blocks(self):
        payload = bytes(range(256)) * 800
        session = FakeSession(payload)
        identity = HTTPObjectIdentity("https://source", len(payload), "fixture-etag", "")
        reader = HTTPRangeReader(
            identity,
            session=session,
            block_size=64 * 1024,
            cache_blocks=2,
        )
        buffered = io.BufferedReader(reader, buffer_size=8192)
        buffered.seek(65000)
        self.assertEqual(buffered.read(2000), payload[65000:67000])
        first_count = reader.request_count
        buffered.seek(65540)
        self.assertEqual(buffered.read(100), payload[65540:65640])
        self.assertEqual(reader.request_count, first_count)
        buffered.close()
        self.assertFalse(session.closed)

    def test_zipfile_reads_central_directory_and_member(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("Env/Data_easy/P000/pose_lcam_front.txt", "0 0 0 0 0 0 1\n")
            archive.writestr(
                "Env/Data_easy/P000/image_lcam_front/000000_lcam_front.png",
                b"png-fixture",
            )
        data = payload.getvalue()
        session = FakeSession(data)
        identity = HTTPObjectIdentity("https://source", len(data), "fixture-etag", "")
        reader = HTTPRangeReader(
            identity,
            session=session,
            block_size=64 * 1024,
            cache_blocks=2,
        )
        with io.BufferedReader(reader) as buffered, zipfile.ZipFile(buffered) as archive:
            self.assertEqual(
                archive.read("Env/Data_easy/P000/pose_lcam_front.txt"),
                b"0 0 0 0 0 0 1\n",
            )
        self.assertGreaterEqual(reader.request_count, 1)


if __name__ == "__main__":
    unittest.main()
