"""Official roster and explicit trial subsets must keep distinct identities."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate


class PrepareTests(unittest.TestCase):
    def prepare(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'benchmark.json'
            evaluate.prepare('mini', output, **kwargs)
            return json.loads(output.read_text())

    def test_complete_mini_retains_170(self):
        result = self.prepare()
        self.assertEqual(len(result['tasks']), 170)
        self.assertEqual(len(result['sample_map']), 170)
        self.assertNotIn('/subset-', result['benchmark_id'])

    def test_trial_keeps_only_requested_slots_and_labels_subset(self):
        result = self.prepare(task=['tv2v:Task_264', 'rv2v:Task_698'])
        self.assertEqual(len(result['sample_map']), 2)
        self.assertEqual({t['task_key'] for t in result['tasks']}, {'tv2v:Task_264', 'rv2v:Task_698'})
        self.assertIn('/subset-', result['benchmark_id'])
        self.assertIn('not a complete', result['scope'])

    def test_common141_is_explicit(self):
        self.assertEqual(len(self.prepare(common_mini=True)['tasks']), 141)
        with self.assertRaises(ValueError): self.prepare(common_mini=True, task=['tv2v:Task_264'])

    def test_full_views_use_shipped_indexes_without_aws(self):
        for view, samples in (('full/main', 850), ('full/transfer', 849)):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'benchmark.json'
                with patch.dict('sys.modules', {'boto3': None}):
                    evaluate.prepare(view, output)
                result = json.loads(output.read_text())
            self.assertEqual(len(result['tasks']), 170)
            self.assertEqual(len(result['sample_map']), samples)

    def test_unknown_task_is_not_silently_skipped(self):
        with self.assertRaises(ValueError): self.prepare(task=['tv2v:Task_999999'])

    def test_one_task_trial_still_uses_task_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bench = root / 'bench.json'; outputs = root / 'outputs'
            evaluate.prepare('mini', bench, task=['tv2v:Task_264'])
            path = outputs / 'tv2v-Task_264/000001.mp4'
            path.parent.mkdir(parents=True); path.write_bytes(b'fixture')
            with patch.object(evaluate.evaluation.media, 'probe', return_value={'frames': 1}):
                result = evaluate.evaluation.import_outputs(bench, outputs, root / 'imports.json', 'fixture', 'fixture')
            self.assertEqual(result['coverage'], {'generated': 1})

    def test_subset_scope_reaches_aggregate_and_html(self):
        from omni_data import workflow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bench = root / 'bench.json'; judgments = root / 'judgments.jsonl'
            evaluate.prepare('mini', bench, task=['tv2v:Task_264'])
            judgments.write_text('')
            generated = root / 'outputs/tv2v-Task_264/000001.mp4'
            generated.parent.mkdir(parents=True); generated.write_bytes(b'fixture')
            imports = root / 'imports.json'
            with patch.object(evaluate.evaluation.media, 'probe', return_value={'frames': 1}):
                evaluate.evaluation.import_outputs(bench, root / 'outputs', imports, 'fixture', 'fixture')
            with self.assertRaisesRegex(ValueError, 'no judgments selected'):
                evaluate.evaluation.recompute(bench, judgments, root / 'unbound.json')
            with self.assertRaisesRegex(ValueError, 'model/run mismatch'):
                evaluate.evaluation.recompute(bench, judgments, root / 'wrong.json', imports=imports, model='other')
            result = evaluate.evaluation.recompute(bench, judgments, root / 'result.json', imports=imports)
            self.assertEqual(result['task_denominator'], 1)
            self.assertEqual(result['coverage'], {'unjudged': 1})
            workflow.report(root / 'result.json', root / 'report.html')
            self.assertIn('not a complete official benchmark score', (root / 'report.html').read_text())


if __name__ == '__main__': unittest.main()
