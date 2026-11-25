from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from botocore.exceptions import ReadTimeoutError

from src.pipeline import config
from src.pipeline.pipeline import enumerate_kaist, load_static_exclusions
from src.pipeline.s3_tar import S3IndexedTar, load_tar_index
from src.pipeline.s3_zip import S3RangeReader


class FakeKaistArchive:
    def __init__(self, sequence_lengths: dict[tuple[str, str], int]):
        self._names = []
        train, test = [], []
        for (set_id, sequence_id), length in sequence_lengths.items():
            split = train if int(set_id.removeprefix("set")) <= 5 else test
            for frame in range(length):
                frame_id = f"{set_id}/{sequence_id}/I{frame:05d}"
                split.append(frame_id)
                for modality in ("visible", "lwir"):
                    self._names.append(
                        f"kaist-cvpr15/images/{set_id}/{sequence_id}/"
                        f"{modality}/I{frame:05d}.jpg"
                    )
        self._manifests = {
            config.KAIST_TRAIN_MANIFEST: (
                ("\n".join(train) + "\n").encode() if train else b""
            ),
            config.KAIST_TEST_MANIFEST: (
                ("\n".join(test) + "\n").encode() if test else b""
            ),
        }

    def names(self) -> tuple[str, ...]:
        return tuple(self._names)

    def read(self, name: str) -> bytes:
        return self._manifests[name]


class FakeS3:
    def __init__(self, *, fail_first_read: bool = False):
        self.ranges = []
        self.fail_first_read = fail_first_read

    def head_object(self, **kwargs):
        return {"ContentLength": 1024, "VersionId": "version-1"}

    def get_object(self, **kwargs):
        self.ranges.append(kwargs)

        class Body:
            def __init__(self, outer):
                self.outer = outer

            def read(self):
                if self.outer.fail_first_read:
                    self.outer.fail_first_read = False
                    raise ReadTimeoutError(endpoint_url="https://example.invalid")
                return b"abc"

        return {"Body": Body(self)}


class KaistPipelineTests(unittest.TestCase):
    def test_enumeration_uses_official_pairing_split_and_native_fps(self):
        candidates = enumerate_kaist(
            FakeKaistArchive({("set00", "V000"): 65, ("set09", "V000"): 80})
        )
        self.assertEqual(len(candidates), 3)
        self.assertEqual([candidate.split for candidate in candidates], [
            "train", "test", "test"
        ])
        self.assertEqual([len(candidate.input_members) for candidate in candidates], [
            60, 60, 20
        ])
        self.assertEqual([candidate.lighting for candidate in candidates], [
            "day", "night", "night"
        ])
        self.assertTrue(all(candidate.fps == 20 for candidate in candidates))
        self.assertEqual(
            candidates[-1].source_id,
            "set09/V000:run-0000:window-0001",
        )
        self.assertTrue(
            candidates[-1].input_members[0].endswith("/visible/I00060.jpg")
        )
        self.assertTrue(
            candidates[-1].target_members[-1].endswith("/lwir/I00079.jpg")
        )

    def test_enumeration_fails_when_manifest_and_pairs_disagree(self):
        archive = FakeKaistArchive({("set00", "V000"): 60})
        archive._names.pop()
        with self.assertRaisesRegex(ValueError, "pairing is incomplete"):
            enumerate_kaist(archive)

    def test_version_bound_range_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            index = Path(temporary) / "index.tsv.gz"
            with gzip.open(index, "wt", encoding="utf-8", newline="") as output:
                output.write("path\toffset_data\tsize\ttype\n")
                output.write("frame.jpg\t512\t3\t0\n")
            members = load_tar_index(index)
            self.assertEqual(members["frame.jpg"].offset_data, 512)
            client = FakeS3()
            archive = S3IndexedTar(
                client,
                "s3://bucket/archive.tar",
                index,
                expected_size=1024,
                expected_version_id="version-1",
                expected_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
            )
            self.assertEqual(archive.read("frame.jpg"), b"abc")
            self.assertEqual(client.ranges[0]["Range"], "bytes=512-514")
            self.assertEqual(client.ranges[0]["VersionId"], "version-1")

    def test_range_reader_retries_stream_timeout(self):
        with tempfile.TemporaryDirectory() as temporary:
            index = Path(temporary) / "index.tsv.gz"
            with gzip.open(index, "wt", encoding="utf-8", newline="") as output:
                output.write("path\toffset_data\tsize\ttype\n")
                output.write("frame.jpg\t512\t3\t0\n")
            client = FakeS3(fail_first_read=True)
            archive = S3IndexedTar(
                client,
                "s3://bucket/archive.tar",
                index,
                expected_size=1024,
                expected_version_id="version-1",
                expected_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
            )
            self.assertEqual(archive.read("frame.jpg"), b"abc")
            self.assertEqual(len(client.ranges), 2)

    def test_flir_zip_reader_is_version_bound_and_retries_timeout(self):
        client = FakeS3(fail_first_read=True)
        reader = S3RangeReader(
            client,
            "bucket",
            "archive.zip",
            block_size=3,
            version_id="version-1",
        )
        self.assertEqual(reader.read(3), b"abc")
        self.assertEqual(len(client.ranges), 2)
        self.assertTrue(
            all(request["VersionId"] == "version-1" for request in client.ranges)
        )

    def test_static_exclusion_manifest_binds_full_audit(self):
        exclusions = load_static_exclusions()
        self.assertEqual(sorted(exclusions), [9, 66, 1185])
        audit = json.loads(
            (
                Path(__file__).parent
                / "2026-07-30_static-motion-audit-v2.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(audit["candidate_count"], 1668)
        self.assertEqual(audit["static_candidate_indices"], [9, 66, 1185])
        self.assertEqual(audit["valid_dynamic_count"], 1665)
        self.assertEqual(
            [exclusions[index]["source_id"] for index in sorted(exclusions)],
            [
                "FkqCGijjAKpABetZZ:run-0000:window-0003",
                "set00/V000:run-0000:window-0000",
                "set07/V001:run-0000:window-0014",
            ],
        )


if __name__ == "__main__":
    unittest.main()
