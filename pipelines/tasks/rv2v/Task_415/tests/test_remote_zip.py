from __future__ import annotations

import functools
import http.server
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from src.pipeline.remote_zip import HTTPRangeSource, RemoteZipError, RemoteZipIndex
from src.pipeline.source_inventory import discover_sequences


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_head(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return None
        size = path.stat().st_size
        requested = self.headers.get("Range")
        if requested:
            unit, value = requested.split("=", 1)
            start_text, end_text = value.split("-", 1)
            start, end = int(start_text), int(end_text)
            if unit != "bytes" or start < 0 or end < start or end >= size:
                self.send_error(416)
                return None
            handle = path.open("rb")
            handle.seek(start)
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.range_length = end - start + 1
            return handle
        self.range_length = None
        return super().send_head()

    def copyfile(self, source, outputfile):
        if self.range_length is None:
            return super().copyfile(source, outputfile)
        remaining = self.range_length
        while remaining:
            chunk = source.read(min(65_536, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


class RemoteZipTests(unittest.TestCase):
    def test_session03_raw_tea1_is_canonical_toolkit_tea2(self):
        class Index:
            def __init__(self):
                suffixes = (
                    "DEPTH/DEPTH.avi",
                    "DEPTH/DEPTH_timestamp.csv",
                    "DRGB/DRGB_timestamp.csv",
                    "LeftEvent/LeftEvent.hdf5",
                    "DRGB/DRGB_h264.mp4",
                )
                self.members = {
                    f"Session_03/tea_1/dataset/{suffix}": mock.MagicMock(
                        name=f"Session_03/tea_1/dataset/{suffix}"
                    )
                    for suffix in suffixes
                }
                for name, member in self.members.items():
                    member.name = name

            def require(self, name):
                return self.members[name]

        sequences = discover_sequences(Index(), "Session_03")
        self.assertEqual(len(sequences), 1)
        self.assertEqual(sequences[0].sequence_key, "Session_03/tea_2")
        self.assertEqual(sequences[0].archive_activity, "tea_1")
        self.assertTrue(all("/tea_1/" in item.name for item in sequences[0].members))

    def test_identity_range_timeout_is_retried(self):
        response = mock.MagicMock()
        response.status = 206
        response.headers = {
            "Content-Length": "1",
            "Content-Range": "bytes 0-0/123",
            "ETag": '"publisher-etag"',
        }
        response.read.return_value = b"P"
        response.geturl.return_value = "https://publisher.example/archive.zip"
        response.__enter__.return_value = response
        with (
            mock.patch(
                "src.pipeline.remote_zip.urllib.request.urlopen",
                side_effect=[TimeoutError("transient publisher timeout"), response],
            ) as urlopen,
            mock.patch("src.pipeline.remote_zip.time.sleep") as sleep,
        ):
            source = HTTPRangeSource("https://publisher.example/archive.zip")
        self.assertEqual(source.size, 123)
        self.assertEqual(source.etag, '"publisher-etag"')
        self.assertEqual(source.probe_method, "GET bytes=0-0")
        self.assertEqual(urlopen.call_count, 2)
        request = urlopen.call_args_list[-1].args[0]
        self.assertEqual(request.get_header("Range"), "bytes=0-0")
        sleep.assert_called_once_with(1)

    def test_sparse_extract_crc_sha_resume_and_collision(self):
        with tempfile.TemporaryDirectory() as temporary_text:
            root = Path(temporary_text)
            archive = root / "source.zip"
            expected = (b"publisher-event-data\n" * 10_000) + b"end"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
                handle.writestr("Session_01/activity/dataset/LeftEvent/LeftEvent.hdf5", expected)
                handle.writestr("other.txt", b"not selected")
            bzip_archive = root / "bzip.zip"
            with zipfile.ZipFile(bzip_archive, "w", compression=zipfile.ZIP_BZIP2) as handle:
                handle.writestr("publisher.bin", expected)
            handler = functools.partial(RangeHandler, directory=str(root))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/{archive.name}"
                index = RemoteZipIndex.load(HTTPRangeSource(url))
                member = "Session_01/activity/dataset/LeftEvent/LeftEvent.hdf5"
                destination = root / "extracted" / "LeftEvent.hdf5"
                first = index.extract_create_only(member, destination, chunk_bytes=113)
                self.assertFalse(first.reused_verified_existing)
                self.assertEqual(destination.read_bytes(), expected)
                second = index.extract_create_only(member, destination, chunk_bytes=127)
                self.assertTrue(second.reused_verified_existing)
                destination.write_bytes(b"collision")
                with self.assertRaises(RemoteZipError):
                    index.extract_create_only(member, destination)
                bzip_index = RemoteZipIndex.load(
                    HTTPRangeSource(f"http://127.0.0.1:{server.server_port}/{bzip_archive.name}")
                )
                bzip_destination = root / "extracted" / "publisher.bin"
                bzip_index.extract_create_only("publisher.bin", bzip_destination, chunk_bytes=97)
                self.assertEqual(bzip_destination.read_bytes(), expected)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
