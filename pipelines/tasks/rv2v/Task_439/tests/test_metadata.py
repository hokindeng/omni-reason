from __future__ import annotations

import unittest

from core import compute_sample_fingerprint, validate_metadata


class MetadataTest(unittest.TestCase):
    def test_canonical_rv2v_metadata_1_0(self) -> None:
        metadata = {
            "schema_version": "1.0",
            "sample_id": "Task_439_reference_guided_liquid_pouring_overflow_status_visualization_000000001",
            "task": {"id": "Task_439", "name": "reference_guided_liquid_pouring_overflow_status_visualization", "modality": "rv2v"},
            "source": {"dataset": "RPAL", "split": "official/water", "sample_id": "water-x", "uri": "s3://bucket/key"},
            "media": {
                "input": {"file": "input_video.mp4", "width": 640, "height": 480, "fps": 30.0, "num_frames": 10},
                "target": {"file": "target_video.mp4", "width": 640, "height": 480, "fps": 30.0, "num_frames": 10},
            },
            "reference": {
                "directory": "reference",
                "assets": [{
                    "path": "reference/overflow_status_example.mp4",
                    "mime_type": "video/mp4",
                    "bytes": 10,
                    "sha256": "b" * 64,
                    "properties": {"width": 640, "height": 480, "fps": 30.0, "num_frames": 12},
                }],
            },
            "pipeline": {"name": "reference_guided_liquid_pouring_overflow_status_visualization", "version": "1.0.0", "commit": "a" * 40},
            "optional": {"material": "water"},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=metadata["sample_id"],
            expected_commit="a" * 40,
        )
