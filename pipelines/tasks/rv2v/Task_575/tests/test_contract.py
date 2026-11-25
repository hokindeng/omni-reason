"""Task575 source, Metadata and safe-resume regressions."""
import copy
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline import pipeline
from src.pipeline.config import PROMPT
from src.pipeline.color_reference import ReferenceBuilder, REFERENCE_PATH, reference_bytes
from src.pipeline.palette import CanonicalPalette, stable_interior
from src.pipeline.source import canonical, select_candidates, sha256_file, source_group, write_new_json


def fixture_palette():
    p = CanonicalPalette()
    p.observe(np.array([[0, 1, 300]], dtype=np.uint16), '00000001')
    return p.specification()


def fixture_reference():
    builder = ReferenceBuilder(5)
    builder.observe(np.array([[0, 1, 300]], dtype=np.uint16))
    return builder.build(fixture_palette())


class TaskChecks(unittest.TestCase):



    def test_diagonal_boundary_is_not_interior(self):
        mask = np.ones((11, 11), dtype=np.uint16)
        mask[3, 3] = 2
        interior = stable_interior(mask)
        self.assertFalse(interior[5, 5])
        self.assertTrue(interior[7, 7])

    def test_source_group_keeps_underscores(self):
        self.assertEqual(source_group('125__qxxSOgqMpc'), '_qxxSOgqMpc')
        with self.assertRaises(ValueError): source_group('../invalid')

    def test_group_crossing_unlabeled_test_is_excluded(self):
        train, test, good = '1_abcdefghijk', '2_abcdefghijk', '3_lmnopqrstuv'
        splits = {'train': [train, good], 'val': [], 'test': [test]}
        frames = {train: (['00000001', '00000004'], ['00000001', '00000004']),
                  good: (['00000002', '00000005'], ['00000002', '00000005']),
                  test: (['00000001', '00000004'], [])}
        candidates, excluded, cross = select_candidates(splits, frames)
        self.assertEqual([r['source_id'] for r in candidates], [good])
        self.assertEqual(cross, ['abcdefghijk'])
        self.assertEqual(len(excluded), 2)

    def test_split_duplicates_and_frame_pair_mismatch_fail(self):
        sid = '1_abcdefghijk'
        with self.assertRaises(ValueError):
            select_candidates({'train': [sid], 'val': [sid], 'test': []}, {})
        with self.assertRaises(ValueError):
            select_candidates({'train': [sid], 'val': [], 'test': []}, {sid: (['00000001'], ['00000002'])})

    def test_irregular_cadence_excludes_whole_sequence(self):
        sid = '1_abcdefghijk'
        frame = ['00000001', '00000004', '00000008']
        candidates, excluded, _ = select_candidates({'train': [sid], 'val': [], 'test': []}, {sid: (frame, frame)})
        self.assertFalse(candidates)
        self.assertEqual(excluded[0]['reasons'], ['nonuniform_native_annotation_cadence'])

    def row(self):
        return {'index': 0, 'source_id': '1_abcdefghijk', 'split': 'train',
                'frames': [{'stem': '00000001', 'rgb_sha256': '1' * 64, 'mask_sha256': '2' * 64}]}

    def test_metadata_contract_and_fingerprint_boundary(self):
        # A synthetic commit string is used only in this in-memory validator fixture.
        metadata = pipeline.metadata_for(self.row(), 64, 48, [0, 1, 300], fixture_palette(), fixture_reference(), '1' * 40, 'a' * 64)
        validate_metadata(metadata, expected_commit='1' * 40)
        changed = copy.deepcopy(metadata)
        changed['pipeline']['commit'] = '2' * 40
        changed['pipeline']['version'] = '9.9.9'
        self.assertEqual(compute_sample_fingerprint(changed), compute_sample_fingerprint(metadata))
        changed['optional']['palette']['labels'][0]['rgb'][0] = 17
        self.assertNotEqual(compute_sample_fingerprint(changed), compute_sample_fingerprint(metadata))
        reversed_optional = dict(reversed(list(metadata['optional'].items())))
        metadata['optional'] = reversed_optional
        self.assertEqual(compute_sample_fingerprint(metadata), metadata['identity']['sample_fingerprint'])

    def test_preview_cannot_pass_formal_metadata(self):
        preview = pipeline.metadata_for(self.row(), 64, 48, [0, 1], fixture_palette(), fixture_reference(), None, 'a' * 64)
        self.assertNotIn('commit', preview['pipeline'])
        with self.assertRaises(ValueError): validate_metadata(preview)

    def test_unrelated_repository_cannot_attest_producing_code(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): pipeline.producing_commit(directory)

    def test_atomic_publish_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / 'new', root / 'existing'
            source.mkdir(); destination.mkdir()
            (source / 'value').write_text('new')
            (destination / 'value').write_text('old')
            with self.assertRaises(OSError): pipeline.rename_new(source, destination)
            self.assertEqual((destination / 'value').read_text(), 'old')
            self.assertEqual((source / 'value').read_text(), 'new')

    def test_json_write_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            write_new_json(path, {'state': 'one'})
            before = path.stat().st_mtime_ns
            write_new_json(path, {'state': 'one'})
            self.assertEqual(before, path.stat().st_mtime_ns)
            with self.assertRaises(ValueError): write_new_json(path, {'state': 'two'})

    def test_resume_hash_tamper_extra_file_and_lock_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, 'inspect_source', return_value=(64, 48, [0, 1], fixture_palette(), fixture_reference())), patch.object(pipeline, 'verify_palette', return_value={'status': 'PASS'}), patch.object(pipeline, 'verify_reference', return_value={'status': 'PASS'}):
            root = Path(directory); output = root / 'samples'; audit = root / 'audit'
            output.mkdir(); audit.mkdir()
            metadata = pipeline.metadata_for(self.row(), 64, 48, [0, 1], fixture_palette(), fixture_reference(), None, 'a' * 64)
            dest = output / metadata['sample_id']; dest.mkdir()
            write_new_json(dest / 'preview.json', metadata)
            (dest / 'prompt.txt').write_text(PROMPT)
            (dest / 'reference').mkdir()
            (dest / REFERENCE_PATH).write_bytes(reference_bytes(fixture_reference()))
            for role in ('input', 'target'): (dest / (role + '_video.mp4')).write_bytes(b'synthetic audit fixture')
            receipt = {'status': 'PASS', 'palette_audit': {'status': 'PASS'}, 'reference_audit': {'status': 'PASS'}, 'code_snapshot_sha256': 'a' * 64, 'inventory_sha256': 'b' * 64,
                       'files': {p.relative_to(dest).as_posix(): {'sha256': sha256_file(p)} for p in dest.rglob('*') if p.is_file()}}
            write_new_json(audit / (metadata['sample_id'] + '.json'), receipt)
            before = {p.relative_to(dest).as_posix(): p.stat().st_mtime_ns for p in dest.rglob('*')}
            args = (self.row(), root, output, audit, None, 'a' * 64, 'b' * 64)
            self.assertEqual(pipeline.produce(*args)['action'], 'skipped')
            self.assertEqual(before, {p.relative_to(dest).as_posix(): p.stat().st_mtime_ns for p in dest.rglob('*')})
            (dest / 'input_video.mp4').write_bytes(b'tampered')
            with self.assertRaises(ValueError): pipeline.produce(*args)
            (dest / 'extra.txt').write_text('unexpected')
            with self.assertRaises(ValueError): pipeline.produce(*args)
            lock = audit / (metadata['sample_id'] + '.lock'); lock.write_text('other worker')
            with self.assertRaises(FileExistsError): pipeline.produce(*args)
            self.assertEqual(lock.read_text(), 'other worker')


if __name__ == '__main__':
    unittest.main(verbosity=2)
