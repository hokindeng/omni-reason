from __future__ import annotations

import io
import random
import sys
import tarfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.annotations import Candidate  # noqa: E402
from src.pipeline.pipeline import _decode_source_frames, select_candidates  # noqa: E402
from src.pipeline.source_stream import iter_s3_group_payloads  # noqa: E402


def candidate(ordinal: int = 0) -> Candidate:
    return Candidate(
        ordinal=ordinal,
        sample_id=f"Task_31_causal_completion_{ordinal:09d}",
        dataset="cap",
        archive_group="cap_1-10",
        accident_type=1,
        video_id=1537 + ordinal,
        source_video_label=f"{1537 + ordinal:06d}",
        weather=1,
        light=1,
        scene=5,
        road=1,
        t_ai=10,
        t_co=20,
        t_ae=30,
        total_frames=40,
        accident_text="not model input",
        cause_text="not model input",
    )


class FakePaginator:
    def __init__(self, key: str, size: int) -> None:
        self.key = key
        self.size = size

    def paginate(self, **_: object):
        yield {"Contents": [{"Key": self.key, "Size": self.size}]}


class FakeS3:
    def __init__(self, key: str, value: bytes) -> None:
        self.key = key
        self.value = value

    def get_paginator(self, _: str) -> FakePaginator:
        return FakePaginator(self.key, len(self.value))

    def get_object(self, **_: object):
        return {"Body": io.BytesIO(self.value)}


class ContractTests(unittest.TestCase):
    def test_archive_order_is_not_treated_as_temporal_order(self) -> None:
        frames = list(range(1, 41))
        random.Random(31).shuffle(frames)
        archive_bytes = io.BytesIO()
        with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
            for frame_number in frames:
                value = f"frame-{frame_number}".encode("ascii")
                info = tarfile.TarInfo(
                    f"CAP-DATA/1-10/1/001537/images/{frame_number:06d}.jpg"
                )
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
        key = (
            "raw/taxonomy/Task_31_causal_completion/MM-AU/"
            "CAP-DATA_chunks/1-10/archive.tar.gz.part_aa"
        )
        payloads = list(
            iter_s3_group_payloads(FakeS3(key, archive_bytes.getvalue()), "cap_1-10", [candidate()])
        )
        self.assertEqual(len(payloads), 1)
        self.assertEqual(
            list(payloads[0].target_frames),
            [f"frame-{value}".encode("ascii") for value in range(5, 21)],
        )
        self.assertEqual(
            list(payloads[0].input_frames),
            [f"frame-{value}".encode("ascii") for value in range(21, 37)],
        )

    def test_first_n_is_stable_and_does_not_renumber(self) -> None:
        values = [candidate(index) for index in range(4)]
        selected = select_candidates(values, num_samples=2, sample_ids=[])
        self.assertEqual(
            [item.sample_id for item in selected],
            [
                "Task_31_causal_completion_000000000",
                "Task_31_causal_completion_000000001",
            ],
        )

    def test_required_window_accepts_total_drift_and_non_one_frame_start(self) -> None:
        value = replace(candidate(), total_frames=400)
        frames = list(range(5, 45))
        random.Random(310).shuffle(frames)
        archive_bytes = io.BytesIO()
        with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
            for frame_number in frames:
                content = f"frame-{frame_number}".encode("ascii")
                info = tarfile.TarInfo(
                    f"CAP-DATA/1-10/1/001537/images/{frame_number:06d}.jpg"
                )
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        key = (
            "raw/taxonomy/Task_31_causal_completion/MM-AU/"
            "CAP-DATA_chunks/1-10/archive.tar.gz.part_aa"
        )
        payloads = list(
            iter_s3_group_payloads(
                FakeS3(key, archive_bytes.getvalue()), "cap_1-10", [value]
            )
        )
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0].actual_total_frames, 40)
        self.assertEqual(payloads[0].first_frame_name, "000005.jpg")
        self.assertEqual(payloads[0].last_frame_name, "000044.jpg")
        self.assertEqual(
            list(payloads[0].target_frames),
            [f"frame-{number}".encode("ascii") for number in range(5, 21)],
        )
        self.assertEqual(
            list(payloads[0].input_frames),
            [f"frame-{number}".encode("ascii") for number in range(21, 37)],
        )

    def test_required_window_fails_closed_when_one_task_frame_is_missing(self) -> None:
        value = replace(candidate(), total_frames=400)
        frames = [number for number in range(5, 46) if number != 21]
        archive_bytes = io.BytesIO()
        with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
            for frame_number in frames:
                content = f"frame-{frame_number}".encode("ascii")
                info = tarfile.TarInfo(
                    f"CAP-DATA/1-10/1/001537/images/{frame_number:06d}.jpg"
                )
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        key = (
            "raw/taxonomy/Task_31_causal_completion/MM-AU/"
            "CAP-DATA_chunks/1-10/archive.tar.gz.part_aa"
        )
        with self.assertRaisesRegex(ValueError, "selected frame numbers"):
            list(
                iter_s3_group_payloads(
                    FakeS3(key, archive_bytes.getvalue()), "cap_1-10", [value]
                )
            )

    def test_metadata_1_2_fingerprint_excludes_pipeline_commit(self) -> None:
        metadata = {
            "schema_version": "1.2",
            "sample_id": "Task_31_causal_completion_000000000",
            "task": {"id": "Task_31", "name": "causal_completion", "modality": "v2v"},
            "source": {
                "dataset": "MM-AU/CAP-DATA",
                "split": "raw",
                "sample_id": "cap:1:1537",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example/",
            },
            "media": {
                role: {
                    "file": f"{role}_video.mp4",
                    "width": 640,
                    "height": 360,
                    "fps": 10.0,
                    "num_frames": 16,
                }
                for role in ("input", "target")
            },
            "pipeline": {"name": "task31", "version": "2", "commit": "a" * 40},
            "optional": {"window_frames": 16},
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, expected_commit="a" * 40, require_1_2=True)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        metadata["pipeline"]["commit"] = "b" * 40
        self.assertEqual(compute_sample_fingerprint(metadata), fingerprint)

    def test_source_detail_is_preserved_without_full_frame_pixelation(self) -> None:
        x = np.arange(640, dtype=np.uint16)[None, :]
        y = np.arange(360, dtype=np.uint16)[:, None]
        source = np.stack(
            (
                np.broadcast_to(x % 256, (360, 640)),
                np.broadcast_to(y % 256, (360, 640)),
                (x + y) % 256,
            ),
            axis=2,
        ).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", source)
        self.assertTrue(ok)
        decoded = _decode_source_frames([encoded.tobytes()] * 16)
        self.assertEqual(len(decoded), 16)
        np.testing.assert_array_equal(decoded[0], source)
        self.assertGreater(len(np.unique(decoded[0].reshape(-1, 3), axis=0)), 80 * 45)


if __name__ == "__main__":
    unittest.main()
