import copy, unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline.team_prompt import binding_for, render_prompt

class TeamPromptTests(unittest.TestCase):
    def test_fixed_mapping_and_goalkeeper(self):
        r={"players":{"left":"yellow shirts and black shorts","right":"green-and-white shirts and white shorts"},"goalkeepers":{"right":"red goalkeeper kit"},"required_goalkeeper_teams":["right"]}
        s=render_prompt(r,{"right"})
        self.assertIn("Use blue for the team wearing yellow shirts and black shorts.",s)
        self.assertIn("Use red for the team wearing green-and-white shirts and white shorts, including their red-clad goalkeeper.",s)
        self.assertNotIn("blue for one team",s)
        self.assertNotIn("other annotated people",s)
        self.assertRaisesRegex(ValueError,"COVERAGE",render_prompt,r,{"left","right"})
        r["goalkeepers"]={}
        self.assertRaisesRegex(ValueError,"APPEARANCE",render_prompt,r,{"right"})
    def test_uninspected_source_rejected(self):
        self.assertRaisesRegex(ValueError,"UNVERIFIED",binding_for,"train:SNGS-999:frames-000000-000149","a"*64)
    def test_label_drift_rejected(self):
        self.assertRaisesRegex(ValueError,"LABEL_IDENTITY",binding_for,"valid:SNGS-056:frames-000000-000149","a"*64)
    def test_color_descriptions_must_distinguish_teams(self):
        r={"players":{"left":"white shirts","right":"white shirts"}}
        self.assertRaisesRegex(ValueError,"AMBIGUOUS",render_prompt,r,set())
