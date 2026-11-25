import unittest
from source_selection import validate_source_selection


def fixture():
    return {'schema': 'task428-source-selection/2', 'sources': [{
        'game': 'bigfish', 'trial': 0, 'window_start': 0, 'domain': 1,
        'source_grounded_design_reason': 'Replace aquatic silhouettes with dry shrubs and dunes.'}]}


class SourceSelectionTests(unittest.TestCase):
    def test_single_design(self):
        self.assertEqual(len(validate_source_selection(fixture())), 1)

    def test_duplicate_input_with_another_design_rejected(self):
        value = fixture()
        second = dict(value['sources'][0], domain=2)
        value['sources'].append(second)
        with self.assertRaisesRegex(ValueError, 'multiple candidate Targets'):
            validate_source_selection(value)

    def test_missing_scene_reason_rejected(self):
        value = fixture()
        value['sources'][0]['source_grounded_design_reason'] = ''
        with self.assertRaises(ValueError):
            validate_source_selection(value)

    def test_unapproved_trial_or_short_window_rejected(self):
        for field, bad in (('trial', 8), ('window_start', 24), ('domain', 5)):
            value = fixture()
            value['sources'][0][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_source_selection(value)
