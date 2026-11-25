import hashlib
import unittest
from release_catalog import GAMES, validate_release_catalog


def fixture():
    rows = [{'candidate_id': game+'-rejected', 'game': game, 'status': 'REJECTED',
             'reasons': ['synthetic fixture, not actual source evidence']} for game in GAMES]
    rows.append({'candidate_id': 'synthetic-qualified', 'game': 'bigfish', 'status': 'QUALIFIED',
        'window_num_frames': 81, 'target_num_frames': 81, 'source_frame_ids': list(range(81)),
        'target_frame_ids': list(range(81)), 'split_group': 'synthetic-source', 'split': 'train',
        'native_audit_sha256': 'a'*64, 'decoded_audit_sha256': 'b'*64,
        'scene_annotation_sha256': 'c'*64, 'renderer_design_sha256': 'd'*64,
        'input_decoded_frame_sha256': [hashlib.sha256(str(i).encode()).hexdigest() for i in range(81)]})
    return {'schema': 'task428-qualified-release-catalog/1', 'status': 'FROZEN',
        'source_games': list(GAMES), 'census_complete': True, 'source_inventory_sha256': 'e'*64,
        'candidates': rows, 'expected_full_units': 1}

class ReleaseBoundaryTests(unittest.TestCase):
    def test_complete_fixture_valid(self):
        self.assertEqual(len(validate_release_catalog(fixture())), 1)

    def test_one_input_two_targets_rejected_for_full(self):
        catalog = fixture()
        second = dict(catalog['candidates'][-1], candidate_id='another-design', renderer_design_sha256='f'*64)
        catalog['candidates'].append(second)
        catalog['expected_full_units'] = 2
        with self.assertRaisesRegex(ValueError, 'multiple qualified Targets'):
            validate_release_catalog(catalog)

    def test_relabelled_input_rejected_for_full(self):
        catalog = fixture()
        second = dict(catalog['candidates'][-1], candidate_id='relabeled', split_group='another-source')
        catalog['candidates'].append(second)
        catalog['expected_full_units'] = 2
        with self.assertRaisesRegex(ValueError, 'Duplicate decoded Input'):
            validate_release_catalog(catalog)

    def test_missing_full_frame_dedup_evidence_rejected(self):
        catalog = fixture()
        catalog['candidates'][-1]['input_decoded_frame_sha256'] = []
        with self.assertRaisesRegex(ValueError, 'all 81 decoded frame hashes'):
            validate_release_catalog(catalog)

    def test_discovery_count_is_not_final_count(self):
        with self.assertRaises(ValueError):
            validate_release_catalog({'formal_gate_b':False,'scope':'bounded discovery, not a Full release census','count':1024,'machine_candidates':453})
    def test_eight_previews_are_not_a_full_release(self):
        with self.assertRaises(ValueError):
            validate_release_catalog({'schema':'task428-review-preparation/1','sample_count':8,'full_release_units':None})
    def test_unverified_full_count_rejected(self):
        with self.assertRaises(ValueError):
            validate_release_catalog({'schema':'task428-qualified-release-catalog/1','status':'DRAFT','expected_full_units':9600})
