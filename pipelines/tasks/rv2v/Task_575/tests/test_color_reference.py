"""Reference identity, late arrivals, tamper rejection and target-blind conditioning."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.base import compute_sample_fingerprint, validate_sample_directory
from src.pipeline.audit_reference import verify_reference
from src.pipeline.color_reference import (ReferenceBuilder, REFERENCE_PATH, reference_asset,
                                          reference_bytes, validate_color_reference)
from src.pipeline.conditioning import load_model_inputs
from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME, VERSION
from src.pipeline.palette import CanonicalPalette


def build(frames):
    palette, reference = CanonicalPalette(), ReferenceBuilder(5)
    for i, mask in enumerate(frames):
        palette.observe(mask, str(i))
        reference.observe(mask)
    specification = palette.specification()
    return specification, reference.build(specification)


def frames():
    return [np.array([[6199, 0, 1], [6199, 1, 1]], dtype=np.uint16),
            np.array([[6100, 0, 1], [6100, 1, 1]], dtype=np.uint16),
            np.array([[6100, 6199, 1], [6100, 6199, 1]], dtype=np.uint16)]


def sample_fixture(root):
    _, reference = build(frames())
    sample_id = f'{TASK_ID}_{TASK_NAME}_000000000'
    root = root / sample_id
    root.mkdir(); (root / 'reference').mkdir()
    (root / REFERENCE_PATH).write_bytes(reference_bytes(reference))
    (root / 'prompt.txt').write_text(PROMPT)
    (root / 'input_video.mp4').write_bytes(b'synthetic input fixture; not retained media')
    (root / 'target_video.mp4').write_bytes(b'ANSWER_VIDEO_MUST_NEVER_BE_READ')
    metadata = {'schema_version': '1.0', 'sample_id': sample_id,
                'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
                'source': {'dataset': 'synthetic-test-only', 'split': 'train', 'sample_id': 'fixture', 'uri': 'generator://Task_575/fixture'},
                'media': {role: {'file': role + '_video.mp4', **reference['video']} for role in ('input', 'target')},
                'reference': {'directory': 'reference', 'assets': [reference_asset(reference)]},
                'pipeline': {'name': TASK_NAME, 'version': VERSION, 'commit': '1' * 40},
                'optional': {'answer_only_sentinel': 'NEVER_INCLUDE_METADATA_IN_MODEL_INPUT'}}
    metadata['identity'] = {'sample_fingerprint': compute_sample_fingerprint(metadata)}
    (root / 'metadata.json').write_text(json.dumps(metadata))
    return root, metadata


class ColorReferenceTests(unittest.TestCase):
    def test_late_arrivals_and_reappearance_have_all_visible_frame_locations(self):
        palette, reference = build(frames())
        self.assertEqual([x['frame_index'] for x in reference['objects'][0]['locations']], [0, 2])
        self.assertEqual([x['frame_index'] for x in reference['objects'][1]['locations']], [1, 2])
        result = verify_reference(iter(frames()), palette, reference)
        self.assertEqual(result['late_objects'], 1)
        self.assertEqual(result['visible_frame_anchors'], 7)
        self.assertEqual(result['additional_source_exclusions'], 0)

    def test_overlapping_bounding_boxes_still_have_distinct_region_points(self):
        mask = np.array([[6199, 6100], [6100, 6199]], dtype=np.uint16)
        palette, reference = build([mask])
        a, b = [x['locations'][0] for x in reference['objects']]
        self.assertEqual(a['bbox_xyxy'], b['bbox_xyxy'])
        self.assertNotEqual(a['point_xy'], b['point_xy'])
        self.assertEqual(verify_reference(iter([mask]), palette, reference)['status'], 'PASS')

    def test_point_is_foreground_even_when_box_center_is_a_hole(self):
        mask = np.array([[6100, 6100, 6100], [6100, 0, 6100], [6100, 6100, 6100]], dtype=np.uint16)
        palette, reference = build([mask])
        x, y = reference['objects'][0]['locations'][0]['point_xy']
        self.assertEqual(mask[y, x], 6100)
        verify_reference(iter([mask]), palette, reference)

    def test_late_background_category_is_retained(self):
        masks = [np.array([[6100, 0]], dtype=np.uint16), np.array([[6100, 1]], dtype=np.uint16)]
        palette, reference = build(masks)
        self.assertEqual(reference['backgrounds'][0]['locations'][0]['frame_index'], 1)
        verify_reference(iter(masks), palette, reference)

    def test_many_instances_are_not_capped_or_filtered(self):
        mask = np.arange(6100, 6200, dtype=np.uint16).reshape(10, 10)
        palette, reference = build([mask])
        self.assertEqual(len(reference['objects']), 100)
        self.assertEqual(verify_reference(iter([mask]), palette, reference)['objects'], 100)

    def test_source_id_permutations_leave_complete_reference_bytes_unchanged(self):
        original_masks = frames(); _, reference = build(original_masks)
        rng = np.random.default_rng(575)
        for _ in range(16):
            lut = np.arange(65536, dtype=np.uint16)
            lut[6100:6200] = 6100 + rng.permutation(100)
            renamed = [lut[m] for m in original_masks]
            palette, changed = build(renamed)
            self.assertEqual(reference_bytes(reference), reference_bytes(changed))
            verify_reference(iter(renamed), palette, changed)

    def test_reference_contains_no_opaque_source_ids_or_segmentation_rasters(self):
        _, reference = build(frames())
        text = reference_bytes(reference).decode()
        for field in ('native_label_id', 'source_instance_index', 'source_uri', 'mask_rle', 'polygon', 'target_video'):
            self.assertNotIn(field, text)

    def test_audit_rejects_wrong_color_category_point_box_and_time(self):
        palette, reference = build(frames())
        for field, value in [('color_rgb', [7, 8, 9]), ('category', 'car')]:
            changed = copy.deepcopy(reference); changed['objects'][0][field] = value
            with self.assertRaises(ValueError): verify_reference(iter(frames()), palette, changed)
        for field, value in [('point_xy', [2, 0]), ('bbox_xyxy', [0, 0, 3, 2]), ('time_seconds', 0.1)]:
            changed = copy.deepcopy(reference); changed['objects'][0]['locations'][0][field] = value
            with self.assertRaises(ValueError): verify_reference(iter(frames()), palette, changed)

    def test_audit_rejects_missing_identity_or_visibility_anchor(self):
        palette, reference = build(frames())
        changed = copy.deepcopy(reference); changed['objects'].pop()
        with self.assertRaises(ValueError): verify_reference(iter(frames()), palette, changed)
        changed = copy.deepcopy(reference); changed['objects'][0]['locations'].pop()
        with self.assertRaises(ValueError): verify_reference(iter(frames()), palette, changed)
        with self.assertRaises(ValueError): verify_reference(iter(frames()[:2]), palette, reference)

    def test_schema_rejects_duplicate_colors_boolean_coordinates_and_unknown_fields(self):
        _, reference = build(frames())
        changed = copy.deepcopy(reference); changed['objects'][1]['color_rgb'] = changed['objects'][0]['color_rgb']
        with self.assertRaises(ValueError): validate_color_reference(changed)
        changed = copy.deepcopy(reference); changed['objects'][0]['locations'][0]['point_xy'][0] = True
        with self.assertRaises(ValueError): validate_color_reference(changed)
        changed = copy.deepcopy(reference); changed['objects'][0]['native_label_id'] = 6199
        with self.assertRaises(ValueError): validate_color_reference(changed)

    def test_reference_inventory_participates_in_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            _, metadata = sample_fixture(Path(directory))
            changed = copy.deepcopy(metadata); changed['reference']['assets'][0]['sha256'] = 'f' * 64
            self.assertNotEqual(compute_sample_fingerprint(metadata), compute_sample_fingerprint(changed))

    def test_model_inputs_include_exact_reference_and_never_need_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = sample_fixture(Path(directory))
            self.assertTrue(validate_sample_directory(root)['valid'])
            (root / 'target_video.mp4').unlink()
            result = load_model_inputs(root)
            self.assertEqual(set(result), {'input_video', 'prompt', 'reference_text'})
            self.assertEqual(result['reference_text'].encode(), (root / REFERENCE_PATH).read_bytes())
            self.assertNotIn('NEVER_INCLUDE_METADATA', json.dumps(result))
            self.assertNotIn('ANSWER_VIDEO', json.dumps(result))

    def test_missing_or_corrupted_reference_cannot_silently_be_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = sample_fixture(Path(directory))
            (root / REFERENCE_PATH).write_text('{}')
            with self.assertRaises(ValueError): load_model_inputs(root)
            with self.assertRaises(ValueError): validate_sample_directory(root)
            (root / REFERENCE_PATH).unlink()
            with self.assertRaises(FileNotFoundError): load_model_inputs(root)

    def test_input_reference_geometry_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root, metadata = sample_fixture(Path(directory))
            metadata['media']['input']['width'] += 1
            (root / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError): load_model_inputs(root)

    def test_empty_or_geometry_changing_source_fails(self):
        with self.assertRaises(ValueError): ReferenceBuilder(5).build({'labels': []})
        builder = ReferenceBuilder(5); builder.observe(np.array([[6100]], dtype=np.uint16))
        with self.assertRaises(ValueError): builder.observe(np.array([[6100, 1]], dtype=np.uint16))


if __name__ == '__main__':
    unittest.main(verbosity=2)
