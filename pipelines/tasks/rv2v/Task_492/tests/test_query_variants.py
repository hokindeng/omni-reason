import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pipeline.query_variants import separation_metrics, separated_pool, select_set, subject_pools, canonical_variant_id
from unittest.mock import patch


class DistinctQueriesTests(unittest.TestCase):
    def test_preview_enumerates_each_base_window_only_once(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from preview_query_variants import base_windows
        catalog = [{'sample_id': 'variant-a1', 'base_sample_id': 'base-a', 'group_id': 'source-a'},
                   {'sample_id': 'variant-a2', 'base_sample_id': 'base-a', 'group_id': 'source-a'},
                   {'sample_id': 'variant-b1', 'base_sample_id': 'base-b', 'group_id': 'source-b'}]
        actual = list(base_windows(catalog))
        self.assertEqual([r['sample_id'] for r in actual], ['base-a', 'base-b'])
        self.assertEqual([r['group_id'] for r in actual], ['source-a', 'source-b'])

    def pair(self):
        xy = np.zeros((81, 2, 2), dtype=float)
        xy[:, 1, 0] = 80
        return xy, np.ones((81, 2), dtype=bool)

    def test_variant_ids_are_distinct_and_grouping_stays_source_local(self):
        base = 'Task_492_synthetic_rgb_to_long_term_point_track_visualization_000003123'
        self.assertNotEqual(canonical_variant_id(base, 1), canonical_variant_id(base, 2))
        self.assertNotEqual(base, canonical_variant_id(base, 1))
        self.assertEqual(canonical_variant_id(base, 1), canonical_variant_id(base, 1))
        with self.assertRaises(ValueError):
            canonical_variant_id(base, 4)

    def test_overlapping_subject_regions_are_excluded(self):
        xy = np.tile(np.array([[30., 50.], [75., 50.], [125., 50.]])[None], (81, 1, 1))
        xy[:, :, 1] += np.arange(81)[:, None] * .3
        mask = np.ones((81, 3), dtype=bool)
        spec = {'groups': [
            {'name': 'a', 'polygons': [[[0, 0], [100, 0], [100, 200], [0, 200]]]},
            {'name': 'b', 'polygons': [[[50, 0], [150, 0], [150, 200], [50, 200]]]}]}
        with patch('pipeline.query_variants.region_spec', return_value=spec), patch(
                'pipeline.query_variants.fixed_camera_motion', return_value={'accepted': np.ones(3, bool)}):
            pools = subject_pools(xy, mask, [640, 360], {}, None, None, None)
        self.assertEqual([(name, ids.tolist()) for name, ids in pools], [('a', [0]), ('b', [2])])

    def test_reordered_ids_are_not_new_queries(self):
        xy, mask = self.pair()
        self.assertFalse(separation_metrics(xy, mask, [0, 1], [1, 0])['passed'])

    def test_different_id_near_identical_position_is_rejected(self):
        xy, mask = self.pair()
        xy[:, 1, 0] = 1
        self.assertFalse(separation_metrics(xy, mask, [0], [1])['passed'])
        self.assertEqual(separated_pool(xy, mask, [1], [[0]]).tolist(), [])

    def test_first_frame_far_but_later_near_is_rejected(self):
        xy, mask = self.pair()
        xy[10:, 1, 0] = 1
        self.assertFalse(separation_metrics(xy, mask, [0], [1])['passed'])

    def test_brief_crossing_does_not_reject_distinct_tracks(self):
        xy, mask = self.pair()
        xy[35:40, 1, 0] = 1
        self.assertTrue(separation_metrics(xy, mask, [0], [1])['passed'])

    def test_invisible_other_points_cannot_prove_distance(self):
        xy, mask = self.pair()
        mask[5:, 1] = False
        self.assertFalse(separation_metrics(xy, mask, [0], [1])['passed'])

    def test_symmetric_check_not_only_one_direction(self):
        xy = np.zeros((81, 3, 2), dtype=float)
        xy[:, 1, 0] = 80
        xy[:, 2, 0] = 160
        xy[20:50, 1, 0] = 1
        xy[50:, 2, 0] = 1
        mask = np.ones((81, 3), dtype=bool)
        self.assertFalse(separation_metrics(xy, mask, [0], [1, 2])['passed'])

    def test_same_set_neighbours_checked_against_all_points(self):
        xy = np.zeros((81, 3, 2), dtype=float)
        xy[:, 1, 0] = 80
        xy[:, 2, 0] = 81
        mask = np.ones((81, 3), dtype=bool)
        self.assertEqual(separated_pool(xy, mask, [2], [[0, 1]]).tolist(), [])

    def test_no_filling_with_nearby_points(self):
        xy = np.zeros((81, 32, 2), dtype=float)
        xy[..., 0] = np.linspace(0, 1, 32)
        mask = np.ones((81, 32), dtype=bool)
        self.assertEqual(select_set(xy, mask, range(32)), [])

    def test_deterministic_unique_spatial_set(self):
        points = np.array([(x * 30, y * 30) for x in range(8) for y in range(8)])
        xy = np.tile(points[None], (81, 1, 1))
        mask = np.ones((81, 64), dtype=bool)
        a = select_set(xy, mask, range(64))
        self.assertEqual(len(set(a)), 16)
        self.assertEqual(a, select_set(xy, mask, reversed(range(64))))


if __name__ == '__main__':
    unittest.main()
