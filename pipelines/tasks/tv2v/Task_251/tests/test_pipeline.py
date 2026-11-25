import hashlib, json, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import _common_window_start, _selected, load_inventory
from src.pipeline.config import INPUT_VIEW, REPO, REVISION, TARGET_VIEW

class Tests(unittest.TestCase):
    def test_inventory_pairing_and_order(self):
        rows = []
        for episode in (1, 0):
            for view in (TARGET_VIEW, INPUT_VIEW):
                rows.append({"repo": REPO, "revision": REVISION,
                             "path": f"videos/chunk-000/{view}/episode_{episode:06d}.mp4",
                             "bytes": 10, "lfs_sha256": "a" * 64})
        payload = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "inventory.jsonl"
            path.write_bytes(payload)
            observed = load_inventory(path, hashlib.sha256(payload).hexdigest())
        self.assertEqual([row["episode"] for row in observed], ["000000", "000001"])

    def test_selection_is_bounded_and_unique(self):
        self.assertEqual(_selected(5, [0, 4], None), [0, 4])
        with self.assertRaises(ValueError):
            _selected(5, [1, 1], None)
        with self.assertRaises(ValueError):
            _selected(5, [5], None)

    def test_common_window_excludes_short_support(self):
        self.assertIsNone(_common_window_start(9, 100))
        self.assertIsNone(_common_window_start(59, 59))
        self.assertEqual(_common_window_start(60, 60), 0)
        self.assertEqual(_common_window_start(62, 64), 1)

if __name__ == "__main__":
    unittest.main()
