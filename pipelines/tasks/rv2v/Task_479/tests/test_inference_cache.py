import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.inference_cache import read_transfer, reserve_attempt, write_transfer


class TransferCacheTest(unittest.TestCase):
    def test_cache_exact_rgb_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = {"pair_id": "test", "commit": "a" * 40}
            image = np.zeros((512, 512, 3), dtype=np.uint8)
            image[:, :, 0] = 73
            self.assertIsNone(read_transfer(root, identity))
            write_transfer(root, identity, image)
            restored = read_transfer(root, identity)
            self.assertEqual(restored.shape, image.shape)
            self.assertEqual(restored.dtype, image.dtype)
            self.assertEqual(restored.tobytes(), image.tobytes())
            with self.assertRaises(FileExistsError):
                write_transfer(root, identity, image)

    def test_ledger_counts_failed_attempts_and_cannot_reset_on_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "calls.jsonl"
            self.assertEqual(reserve_attempt(ledger, {"pair": "a"}, 2), 1)
            self.assertEqual(reserve_attempt(ledger, {"pair": "b"}, 2), 2)
            with self.assertRaises(ValueError):
                reserve_attempt(ledger, {"pair": "a"}, 2)
