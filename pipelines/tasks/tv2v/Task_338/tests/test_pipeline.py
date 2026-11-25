import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("task338_generate", ROOT / "scripts" / "generate.py")
GENERATE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(GENERATE)


class PipelineTest(unittest.TestCase):
    def test_pipeline_version(self):
        self.assertEqual(GENERATE.PIPELINE_VERSION, "1.1.1")

    def test_selection_is_balanced_and_risk_stratified(self):
        data = json.loads((ROOT / "gate_b_selection.json").read_text())
        rows = data["samples"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([x["label"] for x in rows].count(1), 4)
        self.assertEqual([x["label"] for x in rows].count(0), 4)
        self.assertEqual(len({x["date"] for x in rows}), 8)
        self.assertEqual(len({(x["camera_id"], x["view_id"]) for x in rows}), 8)
        self.assertEqual(len({x["ordinal"] for x in rows}), 8)

    def test_prompt_does_not_reveal_sample_answer(self):
        prompt = GENERATE.PROMPT
        self.assertIn("appearance and motion over time", prompt)
        self.assertIn("Steam alone is not smoke", prompt)
        self.assertIn("including smoke mixed with steam", prompt)
        self.assertIn("only steam or weather effects", prompt)
        self.assertIn("Do not classify a plume as smoke solely", prompt)
        self.assertNotIn("clip-level label", prompt)
        self.assertNotIn("positive label", prompt)
        self.assertNotIn("negative label", prompt)
        self.assertNotIn("This clip", prompt)

    def test_canonical_sample_id(self):
        self.assertEqual(GENERATE.sample_id(994), "Task_338_industrial_smoke_emission_status_visualization_000000994")

    def test_source_split_defaults_to_gate_b_and_accepts_full_partitions(self):
        self.assertEqual(GENERATE.source_split({}), "gate-b-risk")
        for value in ("train", "validation", "test"):
            self.assertEqual(GENERATE.source_split({"split": value}), value)

    def test_source_split_rejects_unknown_partition(self):
        with self.assertRaisesRegex(ValueError, "unsupported source split"):
            GENERATE.source_split({"split": "random"})


if __name__ == "__main__":
    unittest.main()
