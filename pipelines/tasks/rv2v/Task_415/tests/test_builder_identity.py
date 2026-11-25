from __future__ import annotations

import hashlib
import tempfile
import unittest
import zlib
import numpy as np
from pathlib import Path

from src.pipeline.generation import conditioning_frames, sequence_source_from_extracted_root, verify_sequence_source
from src.pipeline.contract import FRAME_COUNT, media_role_bindings


class BuilderIdentityTests(unittest.TestCase):
    def test_actual_frame_routing_is_rgb_input_event_reference(self):
        rgb = [np.full((2, 3, 3), n, dtype=np.uint8) for n in range(FRAME_COUNT)]
        events = [np.full((2, 3, 3), 255 - n, dtype=np.uint8) for n in range(FRAME_COUNT)]
        input_frames, reference_frames = conditioning_frames(rgb, events)
        self.assertIs(input_frames, rgb)
        self.assertIs(reference_frames, events)
        self.assertEqual(media_role_bindings()["input"]["stream"], "DRGB")
        self.assertEqual(media_role_bindings()["reference"]["stream"], "LeftEvent")
        self.assertEqual(media_role_bindings()["target"]["stream"], "DEPTH")
        for index in range(FRAME_COUNT):
            self.assertIs(input_frames[index], rgb[index])
            self.assertIs(reference_frames[index], events[index])

    def test_role_swap_never_pads_or_repeats_a_missing_frame(self):
        frames = [np.zeros((1, 1, 3), dtype=np.uint8) for _ in range(FRAME_COUNT)]
        with self.assertRaisesRegex(ValueError, "exactly 81"):
            conditioning_frames(frames[:-1], frames)
        with self.assertRaisesRegex(ValueError, "exactly 81"):
            conditioning_frames(frames, frames[:-1])

    def test_canonical_session03_tea2_reads_only_bound_raw_tea1_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "Session_03" / "tea_1" / "dataset"
            relative_paths = (
                "DEPTH/DEPTH.avi",
                "DEPTH/DEPTH_timestamp.csv",
                "DRGB/DRGB_h264.mp4",
                "DRGB/DRGB_timestamp.csv",
                "LeftEvent/LeftEvent.hdf5",
            )
            receipts = []
            for index, relative in enumerate(relative_paths):
                payload = f"official-session03-member-{index}\n".encode("utf-8")
                path = base / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                receipts.append(
                    {
                        "member": f"Session_03/tea_1/dataset/{relative}",
                        "central_directory_crc32": f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}",
                        "compressed_size": len(payload),
                        "uncompressed_size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
            source = sequence_source_from_extracted_root(
                extraction_root=root,
                session="Session_03",
                activity="tea_2",
                archive_activity="tea_1",
                split="test",
                archive_filename="Session_03.zip",
                archive_file_uuid="0a3ec009-17ee-4bdf-98bc-ddf3c179b8bb",
                archive_bytes=44_820_109_760,
                archive_publisher_md5="3c493416b92368a0e85c56b82b033926",
                member_receipts=receipts,
            )
            self.assertEqual(source.sequence_key, "Session_03/tea_2")
            self.assertEqual(source.archive_activity, "tea_1")
            self.assertEqual(len(verify_sequence_source(source)), 5)
            with self.assertRaisesRegex(ValueError, "frozen toolkit-to-Raw"):
                sequence_source_from_extracted_root(
                    extraction_root=root,
                    session="Session_03",
                    activity="tea_2",
                    archive_activity="tea_2",
                    split="test",
                    archive_filename="Session_03.zip",
                    archive_file_uuid="0a3ec009-17ee-4bdf-98bc-ddf3c179b8bb",
                    archive_bytes=44_820_109_760,
                    archive_publisher_md5="3c493416b92368a0e85c56b82b033926",
                    member_receipts=receipts,
                )

    def test_all_five_sparse_members_are_rehashed_and_crc_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "Session_09" / "sandwich" / "dataset"
            relative_paths = (
                "DEPTH/DEPTH.avi",
                "DEPTH/DEPTH_timestamp.csv",
                "DRGB/DRGB.mp4",
                "DRGB/DRGB_timestamp.csv",
                "LeftEvent/LeftEvent.hdf5",
            )
            receipts = []
            for index, relative in enumerate(relative_paths):
                payload = (f"publisher-member-{index}\n".encode("utf-8")) * 10
                path = base / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                receipts.append(
                    {
                        "member": f"Session_09/sandwich/dataset/{relative}",
                        "central_directory_crc32": f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}",
                        "compressed_size": len(payload),
                        "uncompressed_size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
            source = sequence_source_from_extracted_root(
                extraction_root=root,
                session="Session_09",
                activity="sandwich",
                split="train",
                archive_filename="Session_09.zip",
                archive_file_uuid="347bc7ac-16a0-4b4d-bb98-13d65082b9ad",
                archive_bytes=21_792_476_655,
                archive_publisher_md5="98390d8e1a15e03eec8d7e9f2eb61c98",
                member_receipts=receipts,
            )
            verified = verify_sequence_source(source)
            self.assertEqual(len(verified), 5)
            source.depth_timestamps.write_bytes(b"drift")
            with self.assertRaisesRegex(ValueError, "byte size drift"):
                verify_sequence_source(source)


if __name__ == "__main__":
    unittest.main()
