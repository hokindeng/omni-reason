from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from botocore.exceptions import ClientError
from scripts.stage_raw import _put_multipart, stage
from src.pipeline.config import (
    CANONICAL_PIXEL_FORMAT,
    CANONICAL_PROFILE,
    EXPECTED_DHF1K_CANDIDATES,
    EXPECTED_HOLLYWOOD2_CANDIDATES,
    EXPECTED_TOTAL_CANDIDATES,
    PROMPT_BYTES,
)
from src.pipeline.render import letterbox_for, render_pair
from src.pipeline.source import (
    DHF1K_INVENTORY_SHA256,
    HOLLYWOOD2_AVI_INVENTORY_SHA256,
    HOLLYWOOD2_PTS_AUDIT_SHA256,
    _nearest_native_index,
)


class FakeRawS3:
    def __init__(self, data: bytes | None = None) -> None:
        self.data = data
        self.metadata = {"sha256": hashlib.sha256(data).hexdigest()} if data else {}
        self.parts: dict[int, bytes] = {}
        self.multipart_metadata: dict[str, str] = {}

    def head_object(self, **_: object) -> dict[str, object]:
        if self.data is None:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {
            "ContentLength": len(self.data),
            "Metadata": self.metadata,
        }

    def put_object(self, **kwargs: object) -> dict[str, object]:
        self.data = kwargs["Body"].read()
        self.metadata = dict(kwargs["Metadata"])
        self.put_if_none_match = kwargs["IfNoneMatch"]
        return {}

    def get_object(self, **_: object) -> dict[str, object]:
        return {
            "Body": io.BytesIO(self.data),
            "ETag": '"fixture"',
            "VersionId": "version-1",
            "ServerSideEncryption": "AES256",
            "Metadata": self.metadata,
        }

    def create_multipart_upload(self, **kwargs: object) -> dict[str, object]:
        self.multipart_metadata = dict(kwargs["Metadata"])
        return {"UploadId": "upload-1"}

    def upload_part(self, **kwargs: object) -> dict[str, object]:
        part_number = int(kwargs["PartNumber"])
        self.parts[part_number] = bytes(kwargs["Body"])
        return {
            "ETag": f'"part-{part_number}"',
            "ChecksumSHA256": kwargs["ChecksumSHA256"],
        }

    def complete_multipart_upload(self, **kwargs: object) -> dict[str, object]:
        self.complete_if_none_match = kwargs["IfNoneMatch"]
        self.data = b"".join(self.parts[index] for index in sorted(self.parts))
        self.metadata = self.multipart_metadata
        return {}

    def abort_multipart_upload(self, **_: object) -> None:
        self.aborted = True


class Task133PipelineTests(unittest.TestCase):
    def test_frozen_prompt_and_candidate_counts(self) -> None:
        self.assertEqual(len(PROMPT_BYTES), 196)
        self.assertEqual(
            hashlib.sha256(PROMPT_BYTES).hexdigest(),
            "82f6d50c429a22156164b98f06fe2098121a8718c10a5a4627a122ce4dfbf0e9",
        )
        self.assertEqual(EXPECTED_DHF1K_CANDIDATES, 3_497)
        self.assertEqual(EXPECTED_HOLLYWOOD2_CANDIDATES, 4_043)
        self.assertEqual(EXPECTED_TOTAL_CANDIDATES, 7_540)

    def test_frozen_audit_identities(self) -> None:
        self.assertEqual(
            DHF1K_INVENTORY_SHA256,
            "2a83101e6b3cd3c94ffe1e12f884cc246a3d5839752827c1e6f7f95ba6a82be6",
        )
        self.assertEqual(
            HOLLYWOOD2_AVI_INVENTORY_SHA256,
            "4e2e3b79e8ea7213222f07657ab1181dadd8c00705940357a43d1bf17319c3c5",
        )
        self.assertEqual(
            HOLLYWOOD2_PTS_AUDIT_SHA256,
            "cd75ed3ea063fd945f8f28209f696e78236e5d965b46f709ef3f9d399ccc7f06",
        )

    def test_canonical_raw_inventory_is_complete_and_versioned(self) -> None:
        path = (
            Path(__file__).resolve().parents[1]
            / "source_manifests"
            / "2026-07-31_task133-canonical-raw-inventory-v1.json"
        )
        inventory = json.loads(path.read_text(encoding="utf-8"))
        objects = inventory["objects"]
        self.assertEqual(
            inventory["schema_version"],
            "task133-canonical-raw-inventory/1",
        )
        self.assertEqual(inventory["object_count"], 12)
        self.assertEqual(inventory["total_bytes"], 25_624_308_766)
        self.assertEqual(len(objects), 12)
        self.assertEqual(
            sum(int(record["bytes"]) for record in objects),
            inventory["total_bytes"],
        )
        self.assertEqual(
            len({record["key"] for record in objects}),
            inventory["object_count"],
        )
        self.assertEqual(
            len({record["version_id"] for record in objects}),
            inventory["object_count"],
        )
        self.assertTrue(
            all(record["server_side_encryption"] == "AES256" for record in objects)
        )
        self.assertEqual(
            inventory["version_audit"],
            {
                "current_versions": 12,
                "noncurrent_versions": 0,
                "delete_markers": 0,
            },
        )

    def test_nearest_native_frame_tie_uses_earlier_frame(self) -> None:
        self.assertEqual(_nearest_native_index(1, Fraction(1, 20)), 2)
        self.assertEqual(_nearest_native_index(1, Fraction(1, 25)), 2)

    def test_letterbox_geometry(self) -> None:
        full = letterbox_for(640, 360)
        self.assertEqual(
            (full.width, full.height, full.left, full.top),
            (512, 288, 0, 0),
        )
        pillarbox = letterbox_for(720, 480)
        self.assertEqual(
            (
                pillarbox.width,
                pillarbox.height,
                pillarbox.left,
                pillarbox.top,
            ),
            (432, 288, 40, 0),
        )

    def test_empty_target_is_unchanged_and_heat_never_enters_bars(self) -> None:
        frame = np.full((480, 720, 3), 100, dtype=np.uint8)
        inputs, empty_targets, _, _ = render_pair((frame,), ((),))
        self.assertTrue(np.array_equal(inputs[0], empty_targets[0]))

        _, heat_targets, _, _ = render_pair(
            (frame,),
            (((360.0, 240.0),),),
        )
        self.assertFalse(np.any(heat_targets[0][:, :40]))
        self.assertFalse(np.any(heat_targets[0][:, 472:]))
        self.assertFalse(
            np.array_equal(
                inputs[0][:, 40:472],
                heat_targets[0][:, 40:472],
            )
        )

    def test_codec_contract(self) -> None:
        self.assertEqual(CANONICAL_PROFILE, "High 4:4:4 Predictive")
        self.assertEqual(CANONICAL_PIXEL_FORMAT, "yuv444p")

    def test_scene_cut_detection_does_not_change_empty_targets(self) -> None:
        black = np.zeros((360, 640, 3), dtype=np.uint8)
        white = np.full((360, 640, 3), 255, dtype=np.uint8)
        inputs, targets, _, scene_cuts = render_pair(
            (black, white),
            ((), ()),
        )
        self.assertEqual(scene_cuts, (1,))
        self.assertTrue(np.array_equal(inputs[0], targets[0]))
        self.assertTrue(np.array_equal(inputs[1], targets[1]))

    def test_raw_stage_is_conditional_and_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.bin"
            path.write_bytes(b"task133-raw\n")
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            client = FakeRawS3()
            first = stage(
                client,
                source=path,
                bucket="fixture",
                key="raw/task133/source.bin",
                expected_bytes=path.stat().st_size,
                expected_sha256=checksum,
            )
            self.assertEqual(first["action"], "uploaded")
            self.assertEqual(client.put_if_none_match, "*")
            second = stage(
                client,
                source=path,
                bucket="fixture",
                key="raw/task133/source.bin",
                expected_bytes=path.stat().st_size,
                expected_sha256=checksum,
            )
            self.assertEqual(second["action"], "skipped-valid-existing")

    def test_raw_multipart_completion_is_conditional(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.bin"
            path.write_bytes(b"multipart-fixture")
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            client = FakeRawS3()
            _put_multipart(
                client,
                source=path,
                bucket="fixture",
                key="raw/task133/source.bin",
                expected_bytes=path.stat().st_size,
                expected_sha256=checksum,
            )
            self.assertEqual(client.complete_if_none_match, "*")
            self.assertEqual(client.data, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
