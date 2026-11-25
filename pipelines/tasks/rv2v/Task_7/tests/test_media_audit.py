from __future__ import annotations

import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "scripts"))

try:
    from audit_all_candidates import average_hash, pair_alignment
except ModuleNotFoundError:
    average_hash = None
    pair_alignment = None


@unittest.skipIf(average_hash is None, "PyAV audit dependencies are not installed")
class MediaAuditTests(unittest.TestCase):
    def test_average_hash_is_stable(self) -> None:
        self.assertEqual(average_hash(bytes([0, 255] * 128)), "55" * 32)

    def test_pair_alignment(self) -> None:
        media = {
            "width": 1248,
            "height": 720,
            "average_rate": "10/1",
            "frame_count": 81,
            "duration_seconds": 8.1,
            "pts_complete": True,
        }
        self.assertTrue(pair_alignment(media, dict(media))["pass"])
        changed = dict(media, frame_count=80)
        self.assertFalse(pair_alignment(media, changed)["pass"])
