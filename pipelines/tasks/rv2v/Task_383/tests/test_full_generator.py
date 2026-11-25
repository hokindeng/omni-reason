from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.config import FRAME_COUNT  # noqa: E402
from src.pipeline.full_generator import clip_path, read_clip, validate_clip, write_clip  # noqa: E402


def episode() -> dict[str, object]:
    return {
        "episode_id": "lab+user+2023-01-01-00h-00m-00s",
        "source_shard": "r2d2_faceblur-train.tfrecord-00000-of-02048",
        "source_shard_local_index": 3,
        "window_start": 20,
    }


class FullGeneratorTests(unittest.TestCase):
    def test_clip_cache_round_trip_is_identity_bound(self) -> None:
        record = episode()
        frames = [f"jpeg-{index}".encode() for index in range(FRAME_COUNT)]
        with tempfile.TemporaryDirectory() as directory:
            path = clip_path(Path(directory), str(record["episode_id"]))
            write_clip(path, record, frames)
            self.assertTrue(validate_clip(path, record))
            self.assertEqual(read_clip(path, record), frames)
            changed = dict(record)
            changed["window_start"] = 21
            self.assertFalse(validate_clip(path, changed))
            with self.assertRaisesRegex(ValueError, "invalid cached clip"):
                read_clip(path, changed)

    def test_corrupt_clip_fails_closed(self) -> None:
        record = episode()
        frames = [b"frame"] * FRAME_COUNT
        with tempfile.TemporaryDirectory() as directory:
            path = clip_path(Path(directory), str(record["episode_id"]))
            write_clip(path, record, frames)
            with path.open("r+b") as handle:
                handle.seek(-40, 2)
                handle.write(b"broken")
            self.assertFalse(validate_clip(path, record))

    def test_clip_inventory_rejects_extra_member(self) -> None:
        record = episode()
        frames = [b"frame"] * FRAME_COUNT
        with tempfile.TemporaryDirectory() as directory:
            path = clip_path(Path(directory), str(record["episode_id"]))
            write_clip(path, record, frames)
            with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("unexpected.txt", "unexpected")
            self.assertFalse(validate_clip(path, record))


if __name__ == "__main__":
    unittest.main()
