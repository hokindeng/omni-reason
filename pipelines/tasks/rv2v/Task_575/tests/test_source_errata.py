"""Publisher erratum scope, unchanged Raw, and complete pixel accounting."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from src.pipeline.source_errata import SOURCE_ID, corrected_mask, correction_record
from src.pipeline.palette import CanonicalPalette, colorize
from src.pipeline.color_reference import ReferenceBuilder
from src.pipeline.audit_palette import verify_palette
from src.pipeline.audit_reference import verify_reference
from core.base import compute_sample_fingerprint
from test_contract import fixture_palette, fixture_reference
from src.pipeline.pipeline import metadata_for


class SourceErrataTests(unittest.TestCase):
    def test_confirmed_pixels_become_void_without_changing_raw(self):
        mask = np.array([[0, 200, 6100], [15, 200, 2]], dtype=np.uint16)
        before = mask.copy()
        corrected = corrected_mask(mask, SOURCE_ID)
        np.testing.assert_array_equal(mask, before)
        np.testing.assert_array_equal(corrected, [[0, 0, 6100], [15, 0, 2]])
        self.assertEqual(corrected.dtype, np.uint16)

    def test_unknown_source_and_wrong_dtype_fail_closed(self):
        with self.assertRaises(ValueError):
            corrected_mask(np.array([[200]], dtype=np.uint16), 'unconfirmed_source')
        with self.assertRaises(ValueError):
            corrected_mask(np.array([[200]], dtype=np.uint8), SOURCE_ID)

    def test_unaffected_masks_are_identical(self):
        mask = np.array([[0, 2, 6100]], dtype=np.uint16)
        self.assertIs(corrected_mask(mask, SOURCE_ID), mask)
        self.assertIs(corrected_mask(mask, 'other_source'), mask)

    def test_accounting_pins_original_hash_and_every_affected_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'panomasks' / SOURCE_ID
            folder.mkdir(parents=True)
            row = {'source_id': SOURCE_ID, 'frames': []}
            for index, mask in enumerate([[[200, 200], [0, 15]], [[0, 15], [0, 15]], [[200, 0], [0, 15]]]):
                stem = str(index)
                path = folder / (stem + '.png')
                Image.fromarray(np.array(mask, dtype=np.uint16)).save(path)
                row['frames'].append({'stem': stem, 'mask_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            record = correction_record(root, row)[0]
            self.assertEqual(record['corrected_pixels'], 3)
            self.assertEqual([r['source_frame_id'] for r in record['frames']], ['0', '2'])
            self.assertFalse(record['raw_files_modified'])
            (folder / '0.png').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                correction_record(root, row)

    def test_corrected_void_is_black_and_creates_no_reference_object(self):
        mask = corrected_mask(np.array([[200, 15], [6100, 0]], dtype=np.uint16), SOURCE_ID)
        tracker = CanonicalPalette(); tracker.observe(mask, 'f0')
        palette = tracker.specification()
        builder = ReferenceBuilder(5); builder.observe(mask); reference = builder.build(palette)
        self.assertEqual(colorize(mask, palette)[0, 0].tolist(), [0, 0, 0])
        self.assertEqual([r['id'] for r in reference['backgrounds']], ['background_015'])
        self.assertEqual(verify_palette([mask], ['f0'], palette)['status'], 'PASS')
        self.assertEqual(verify_reference([mask], palette, reference)['status'], 'PASS')

    def test_correction_provenance_is_bound_into_metadata_fingerprint(self):
        row = {'index': 0, 'source_id': '1_abcdefghijk', 'split': 'train',
               'frames': [{'stem': '00000001', 'rgb_sha256': '1' * 64, 'mask_sha256': '2' * 64}]}
        common = (row, 64, 48, [0, 1, 300], fixture_palette(), fixture_reference(), '1' * 40, 'a' * 64)
        baseline = metadata_for(*common)
        corrected = metadata_for(*common, corrections=[{'from_native_label': 200, 'to_native_label': 0}])
        self.assertNotEqual(compute_sample_fingerprint(baseline), compute_sample_fingerprint(corrected))


if __name__ == '__main__':
    unittest.main()
