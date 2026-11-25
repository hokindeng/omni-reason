"""Regression tests for observable, unique instance colors; no Raw data needed."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.audit_palette import verify_palette
from src.pipeline.config import PROMPT, VERSION
from src.pipeline.palette import (CATEGORIES, CanonicalPalette, canonical_color,
                                  colorize, decode_label)


def specification(frames):
    tracker = CanonicalPalette()
    for i, frame in enumerate(frames):
        tracker.observe(frame, str(i))
    return tracker.specification()


def rows(spec):
    return {r['native_label_id']: r for r in spec['labels']}


class UniquePaletteTests(unittest.TestCase):
    def test_native_ids_do_not_order_first_frame(self):
        frame = np.array([[6199, 0, 6100]], dtype=np.uint16)
        result = rows(specification([frame]))
        self.assertEqual(result[6199]['canonical_instance_index'], 0)
        self.assertEqual(result[6100]['canonical_instance_index'], 1)

    def test_first_frame_precedes_later_leftmost_object(self):
        frames = [np.array([[0, 0, 6199]], dtype=np.uint16), np.array([[6100, 0, 6199]], dtype=np.uint16)]
        result = rows(specification(frames))
        self.assertEqual(result[6199]['canonical_instance_index'], 0)
        self.assertEqual(result[6100]['canonical_instance_index'], 1)

    def test_leftmost_column_then_topmost_row_in_that_column(self):
        frame = np.array([[0, 6199, 6199], [6101, 0, 0], [6100, 6100, 0]], dtype=np.uint16)
        result = rows(specification([frame]))
        self.assertEqual([result[i]['canonical_instance_index'] for i in (6101, 6100, 6199)], [0, 1, 2])

    def test_first_pixel_breaks_identical_bounding_boxes_without_ids(self):
        frame = np.array([[6199, 6100], [6100, 6199]], dtype=np.uint16)
        result = rows(specification([frame]))
        self.assertEqual(result[6199]['canonical_instance_index'], 0)
        self.assertEqual(result[6100]['canonical_instance_index'], 1)

    def test_crossing_disappearance_and_reappearance_never_renumber(self):
        frames = [np.array([[6199, 0, 6100]], dtype=np.uint16), np.array([[6100, 0, 0]], dtype=np.uint16),
                  np.array([[6100, 0, 6199]], dtype=np.uint16)]
        spec = specification(frames)
        self.assertEqual(colorize(frames[0], spec)[0, 0].tolist(), colorize(frames[2], spec)[0, 2].tolist())
        self.assertNotEqual(colorize(frames[0], spec)[0, 0].tolist(), colorize(frames[2], spec)[0, 0].tolist())

    def test_rank_resets_per_category_and_stuff_stays_fixed(self):
        frame = np.array([[6199, 4999, 15, 0]], dtype=np.uint16)
        result = rows(specification([frame]))
        self.assertEqual(result[6199]['canonical_instance_index'], 0)
        self.assertEqual(result[4999]['canonical_instance_index'], 0)
        self.assertEqual(result[15]['rgb'], list(canonical_color(15)))
        self.assertEqual(result[0]['rgb'], [0, 0, 0])

    def test_disconnected_visible_parts_keep_one_identity(self):
        frame = np.array([[6199, 6100, 6199]], dtype=np.uint16)
        self.assertEqual(len([r for r in specification([frame])['labels'] if r['kind'] == 'thing']), 2)

    def test_random_bijective_source_id_renaming_preserves_every_rgb_pixel(self):
        frames = [np.array([[6198, 15, 6103], [0, 6198, 6103]], dtype=np.uint16),
                  np.array([[6172, 0, 6103], [6198, 15, 6172]], dtype=np.uint16)]
        original = specification(frames)
        rng = np.random.default_rng(575)
        for _ in range(32):
            permutation = rng.permutation(100)
            lut = np.arange(65536, dtype=np.uint16)
            lut[6100:6200] = 6100 + permutation
            renamed = [lut[f] for f in frames]
            spec = specification(renamed)
            for a, b in zip(frames, renamed):
                np.testing.assert_array_equal(colorize(a, original), colorize(b, spec))
            self.assertEqual(verify_palette(iter(renamed), ['0', '1'], spec)['status'], 'PASS')

    def test_all_legal_palette_colors_are_distinct_and_nonblack(self):
        colors = []
        for item in CATEGORIES:
            ranks = range(100) if item['isthing'] else [None]
            colors.extend(canonical_color(item['id'] + 1, rank) for rank in ranks)
        self.assertEqual(len(colors), 5866)
        self.assertEqual(len(set(colors)), len(colors))
        self.assertNotIn((0, 0, 0), colors)

    def test_invalid_native_labels_and_masks_fail(self):
        for label in (61, 1500, 12500, 65535):
            with self.assertRaises(ValueError): decode_label(label)
        for mask in (np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2, 1), dtype=np.uint16), np.zeros((0, 2), dtype=np.uint16)):
            with self.assertRaises(ValueError): CanonicalPalette().observe(mask, '0')
        with self.assertRaises(ValueError): canonical_color(61, 100)

    def test_colorize_rejects_missing_mapping(self):
        with self.assertRaises(ValueError):
            colorize(np.array([[6100]], dtype=np.uint16), {'labels': []})

    def test_independent_oracle_rejects_tampered_rank_color_and_position(self):
        frames = [np.array([[6199, 0, 6100]], dtype=np.uint16)]
        spec = specification(frames)
        self.assertEqual(verify_palette(iter(frames), ['0'], spec)['status'], 'PASS')
        for field, bad in [('canonical_instance_index', 17), ('rgb', [1, 2, 3]), ('category_name', 'car')]:
            changed = copy.deepcopy(spec)
            next(r for r in changed['labels'] if r['native_label_id'] == 6199)[field] = bad
            with self.assertRaises(ValueError): verify_palette(iter(frames), ['0'], changed)
        changed = copy.deepcopy(spec)
        changed['labels'][0]['first_appearance']['x'] = 99
        with self.assertRaises(ValueError): verify_palette(iter(frames), ['0'], changed)

    def test_independent_oracle_rejects_missing_frames_or_labels(self):
        frames = [np.array([[6199, 0, 6100]], dtype=np.uint16)]
        spec = specification(frames)
        with self.assertRaises(ValueError): verify_palette(iter([]), ['0'], spec)
        with self.assertRaises(ValueError): verify_palette(iter(frames), [], spec)
        spec['labels'].pop()
        with self.assertRaises(ValueError): verify_palette(iter(frames), ['0'], spec)

    def test_prompt_is_short_natural_language_and_requires_json_reference(self):
        self.assertEqual(VERSION, '0.3.1')
        self.assertLess(len(PROMPT.split()), 80)
        self.assertIn('supplied JSON reference', PROMPT)
        self.assertIn('occlusion or reappearance', PROMPT)
        for text in ('category_id', 'floor(', 'code=', '128*', '124', 'metadata.json'):
            self.assertNotIn(text, PROMPT)


if __name__ == '__main__':
    unittest.main()
