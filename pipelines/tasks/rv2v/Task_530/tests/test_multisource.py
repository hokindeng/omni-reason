import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.multisource import Adapter, active_lineage, load_catalog, render_case
from src.source import parse_tracks

class ExpandedTests(unittest.TestCase):
    def test_exact_division_and_recursive_daughters(self):
        tracks, children = parse_tracks('1 0 7 0\n2 8 15 1\n3 8 23 1\n4 16 23 2\n5 16 23 2\n9 0 23 0')
        rows = active_lineage(tracks, children, 1, 0, 23)
        self.assertEqual(rows[0], [1]); self.assertEqual(rows[7], [1])
        self.assertEqual(rows[8], [2, 3]); self.assertEqual(rows[16], [3, 4, 5])
        self.assertNotIn(9, {i for row in rows for i in row})

    def test_missing_daughter_fails(self):
        tracks, children = parse_tracks('1 0 7 0\n2 8 23 1')
        with self.assertRaises(ValueError): active_lineage(tracks, children, 1, 0, 23)

    def test_temporal_gap_fails(self):
        tracks, children = parse_tracks('1 0 7 0\n2 9 23 1\n3 9 23 1')
        with self.assertRaises(ValueError): active_lineage(tracks, children, 1, 0, 23)

    def test_no_division_fails(self):
        tracks, children = parse_tracks('1 0 30 0')
        with self.assertRaises(ValueError): active_lineage(tracks, children, 1, 0, 23)

    def test_reference_cannot_name_future_cell(self):
        tracks, children = parse_tracks('1 0 7 0\n2 8 23 1\n3 8 23 1')
        with self.assertRaises(ValueError): active_lineage(tracks, children, 2, 0, 23)

    def test_cache_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Adapter.__new__(Adapter); a.cache = Path(directory)
            expected = hashlib.sha256(b'original').hexdigest()
            a.objects = {'x': {'sha256': expected, 'version_id': 'version'}}
            (a.cache / (expected + '.bin')).write_bytes(b'changed')
            with self.assertRaises(ValueError): a.read('x')

    def test_source_balanced_selection_and_first_n(self):
        manifest, all_samples = load_catalog(ROOT, 'expanded-validation')
        self.assertEqual({c['dataset'] for c in all_samples}, set(manifest['sources']))
        self.assertEqual(load_catalog(ROOT, 'expanded-validation', 3)[1], all_samples[:3])
        for n in [0, -1, len(all_samples) + 1]:
            with self.assertRaises(ValueError): load_catalog(ROOT, 'expanded-validation', n)

    def test_variable_shape_and_same_scene(self):
        tracks, children = parse_tracks('1 0 7 0\n2 8 23 1\n3 8 23 1')
        def frames():
            for f in range(24):
                raw = np.tile(np.arange(160, dtype=np.uint16), (96, 1)) * 100
                mask = np.zeros(raw.shape, np.uint16)
                if f < 8: mask[35:42, 50:57] = 1
                else:
                    mask[32:39, 42:49] = 2
                    mask[48:55, 65:72] = 3
                yield f, raw, mask
        adapter = SimpleNamespace(candidate={'query_track': 1, 'start_frame': 0, 'end_frame': 23}, tracks=tracks, children=children, frames=frames)
        inputs, targets, marks, contrast, size = render_case(adapter)
        self.assertEqual(size, (160, 96)); self.assertEqual(len(inputs), 24)
        self.assertEqual(marks[0]['active_ids'], [1]); self.assertEqual(marks[8]['active_ids'], [2, 3])
        self.assertTrue(np.array_equal(inputs[0][:, :, 0], inputs[0][:, :, 1]))
        self.assertTrue(np.array_equal(inputs[0][0:10], targets[0][0:10]))
        changed = np.any(inputs[0] != targets[0], axis=2)
        self.assertTrue(np.all(targets[0][changed] == [255, 255, 0]))

if __name__ == '__main__': unittest.main()
