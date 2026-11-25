"""Language fixtures only; no claim that a newly selected video was inspected."""
import json
from pathlib import Path
import unittest
from scene_prompt_contract import BackgroundDescription, Replacement, ScenePlan

ROOT = Path(__file__).resolve().parents[1]


class SceneLanguageTests(unittest.TestCase):
    def test_requested_depth_order_and_precise_details(self):
        data = json.loads((ROOT/'configs/2026-09-11_background-instructions-v2.json').read_text())
        self.assertFalse(data['formal_gate_b'])
        # Historical witnesses are used for text testing, not new selections.
        old = json.loads((ROOT/'configs/2026-09-11_review-candidates.json').read_text())
        for index, item in enumerate(data['examples']):
            replacements = tuple(Replacement('feature-'+str(i), *change, 'a'*64,
                (0, 40, 80), (0, 40, 80)) for i, change in enumerate(old['selected'][index]['changes']))
            plan = ScenePlan('text-only', 0, tuple(range(81)), tuple(range(81)),
                item['target_scene'], replacements, 'b'*64,
                background=BackgroundDescription.from_dict(item['background']))
            prompt = plan.prompt()
            self.assertIn('Remove the water backdrop, seaweed, coral, decorative anchor', prompt)
            self.assertNotIn('richly detailed', prompt)
            self.assertNotIn('Procgen', prompt)
            if index == 0:
                words = ['pale blue sky', 'bright sun', 'sandstone formations', 'sand dunes', 'dry sandy ground', 'dry shrubs']
            else:
                words = ['pale blue-gray sky', 'jagged mountains', 'snow-covered mountain slopes', 'snowfield', 'evergreen trees']
                self.assertNotIn('partially buried', prompt)
            offsets = [prompt.index(word) for word in words]
            self.assertEqual(offsets, sorted(offsets))
