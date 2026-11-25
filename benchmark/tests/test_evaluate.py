"""Offline adapter tests; fixture judgments are not model measurements.

SPDX-License-Identifier: Apache-2.0
Run on the release worker: python3 -m unittest discover -s benchmark/tests -v
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as adapter


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bench = self.root / 'benchmark.json'
        self.imports = self.root / 'import.json'
        self.binding = self.root / 'binding.json'
        self.run = self.root / 'judge-run'
        self.output = self.root / 'judgments.jsonl'
        self.tasks = [f'tv2v:Task_{i}' for i in range(1, 9)]
        self.digest = hashlib.sha256(b'fixture-output').hexdigest()
        dump(self.bench, {'schema': 'omni-core-benchmark/1', 'benchmark_id': 'unit-fixture',
                         'setting': 'mini', 'threshold': 1,
                         'tasks': [{'task_key': task, 'sample_ids': ['000001']} for task in self.tasks]})
        states = ['generated'] * 5 + ['missing', 'unsupported', 'generation_failure']
        imported = [{'task_key': task, 'sample_id': '000001', 'model': 'fixture-model', 'run': 'fixture-run',
                     'status': status, 'output_sha256': self.digest if status == 'generated' else None,
                     **({'bytes': 14} if status == 'generated' else {})}
                    for task, status in zip(self.tasks, states)]
        dump(self.imports, {'schema': 'omni-output-import/1', 'benchmark_sha256': adapter.metadata.sha_file(self.bench),
                           'model': 'fixture-model', 'run': 'fixture-run', 'rows': imported})
        prepared = [{'task_id': task, 'sample_id': '000001', 'prompt': 'Fixture only',
                     'input': '/fixture/input.mp4', 'target': '/fixture/target.mp4', 'reference': None,
                     'output': '/fixture/' + task.replace(':', '-') + '/000001.mp4'} for task in self.tasks[:5]]
        raw_input = self.root / 'input.jsonl'; adapter.write_jsonl(raw_input, prepared)
        snapshots = self.run / 'snapshots'; snapshots.mkdir(parents=True)
        (snapshots / 'task-cores.json').write_text('{"fixture":true}')
        (snapshots / 'CORE_ONLY.md').write_text('Fixture only')
        shas = {p.name: adapter.metadata.sha_file(p) for p in snapshots.iterdir()}
        dump(self.run / 'run.json', {'run_id': 'fixture-judge-run', 'protocol': {'name': 'core-only'},
                                    'config': {'protocol': 'core-only'}, 'snapshots': shas,
                                    'instruction_file': 'CORE_ONLY.md'})
        dump(self.binding, {'schema': 'omni-judge-binding/1', 'benchmark_sha256': adapter.metadata.sha_file(self.bench),
                            'imports_sha256': adapter.metadata.sha_file(self.imports), 'model': 'fixture-model',
                            'run': 'fixture-run', 'protocol': 'core-only', 'samples': prepared,
                            'judge_input_sha256': adapter.metadata.sha_file(raw_input),
                            'core_snapshot_sha256': shas['task-cores.json'], 'instruction_sha256': shas['CORE_ONLY.md']})
        jobs = []
        self.exports = []
        for i, sample in enumerate(prepared):
            key = adapter.sample_key(sample['task_id'], sample['sample_id'])
            state = ['Completed', 'Completed', 'Completed', 'Failed', 'Pending'][i]
            decision = {'state': 'judged' if i < 2 else 'insufficient_evidence',
                        'verdict': ['Pass', 'Fail', None][i]} if i < 3 else None
            result = {'task_id': sample['task_id'], 'sample_id': sample['sample_id'],
                      'protocol': 'core-only', 'evaluation': decision} if decision else None
            jobs.append((key, json.dumps(sample), state, json.dumps(result) if result else None))
            self.exports.append({'task_id': sample['task_id'], 'sample_id': sample['sample_id'],
                                 'status': state, 'attempts': 1, **(result or {})})
            if i < 3:
                dump(self.run / 'samples' / key / 'media.json',
                     [{'role': 'output', 'path': '/input/asset_0002.mp4', 'bytes': 14, 'sha256': self.digest}])
        with sqlite3.connect(self.run / 'state.sqlite') as db:
            db.execute('CREATE TABLE jobs (key TEXT, payload TEXT, status TEXT, result TEXT)')
            db.executemany('INSERT INTO jobs VALUES (?,?,?,?)', jobs)
        adapter.write_jsonl(self.run / 'results.jsonl', self.exports)

    def convert(self):
        return adapter.convert(self.bench, self.imports, self.run, self.binding, self.output)

    def overwrite_export(self, records):
        (self.run / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))

    def test_complete_chain_preserves_coverage_and_repeated_local_ids(self):
        receipt = self.convert()
        self.assertEqual(receipt['rows'], 7)
        self.assertEqual(len(receipt['pending_or_running_unjudged']), 1)
        self.assertEqual(len(receipt['execution_failures_before_staging']), 1)
        result = adapter.evaluation.recompute(self.bench, self.output, self.root / 'report.json', imports=self.imports)
        self.assertEqual(result['task_denominator'], 8)
        self.assertEqual(result['task_pass'], 1)
        self.assertEqual(result['task_pass_rate'], .125)
        self.assertEqual(result['coverage'], dict.fromkeys([
            'Pass', 'Fail', 'insufficient_evidence', 'execution_failure', 'unjudged',
            'missing', 'unsupported', 'generation_failure'], 1))
        self.assertEqual(result['output_binding'], 'MATCHED_IMPORT')

    def test_reject_changed_judged_video(self):
        path = self.run / 'samples' / adapter.sample_key(self.tasks[0], '000001') / 'media.json'
        value = json.loads(path.read_text()); value[0]['sha256'] = '0' * 64; dump(path, value)
        with self.assertRaisesRegex(ValueError, 'different output bytes'):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_reject_completed_without_media_evidence(self):
        path = self.run / 'samples' / adapter.sample_key(self.tasks[0], '000001') / 'media.json'
        path.rename(path.with_suffix('.retained'))
        with self.assertRaisesRegex(ValueError, 'lacks staged-media'):
            self.convert()

    def test_reject_wrong_protocol_or_snapshot(self):
        path = self.run / 'run.json'; value = json.loads(path.read_text())
        value['protocol']['name'] = 'foreign-protocol'; dump(path, value)
        with self.assertRaisesRegex(ValueError, 'GPT-as-Judge'):
            self.convert()
        value['protocol']['name'] = 'core-only'; dump(path, value)
        (self.run / 'snapshots/task-cores.json').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'snapshot bytes'):
            self.convert()

    def test_gpt_as_judge_run_preserves_the_same_coverage(self):
        path = self.run / 'run.json'; value = json.loads(path.read_text())
        value['protocol']['name'] = value['config']['protocol'] = 'gpt-as-judge'; dump(path, value)
        value = json.loads(self.binding.read_text()); value['protocol'] = 'gpt-as-judge'; dump(self.binding, value)
        for row in self.exports:
            if 'protocol' in row:
                row['protocol'] = 'gpt-as-judge'
        self.overwrite_export(self.exports)
        with sqlite3.connect(self.run / 'state.sqlite') as db:
            for key, raw in db.execute('SELECT key,result FROM jobs WHERE result IS NOT NULL').fetchall():
                result = json.loads(raw); result['protocol'] = 'gpt-as-judge'
                db.execute('UPDATE jobs SET result=? WHERE key=?', (json.dumps(result), key))
        self.test_complete_chain_preserves_coverage_and_repeated_local_ids()

    def test_reject_mixed_result_protocol(self):
        self.exports[0]['protocol'] = 'gpt-as-judge'; self.overwrite_export(self.exports)
        with self.assertRaises(ValueError):
            self.convert()

    def test_reject_stale_export_and_foreign_identity(self):
        self.exports[0]['status'] = 'Running'; self.overwrite_export(self.exports)
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.convert()
        self.exports[0]['task_id'] = 'tv2v:Task_99'; self.overwrite_export(self.exports)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.convert()

    def test_reject_same_output_wrong_prompt(self):
        with sqlite3.connect(self.run / 'state.sqlite') as db:
            key, payload = db.execute('SELECT key,payload FROM jobs LIMIT 1').fetchone()
            value = json.loads(payload); value['prompt'] = 'Different instruction'
            db.execute('UPDATE jobs SET payload=? WHERE key=?', (json.dumps(value), key))
        with self.assertRaisesRegex(ValueError, 'prepared evidence'):
            self.convert()

    def test_reject_duplicate_result_and_conflicting_insufficiency(self):
        self.overwrite_export(self.exports + [self.exports[0]])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.convert()
        self.exports[2]['evaluation']['verdict'] = 'Fail'; self.overwrite_export(self.exports)
        with sqlite3.connect(self.run / 'state.sqlite') as db:
            key = adapter.sample_key(self.tasks[2], '000001')
            result = {k: self.exports[2][k] for k in ['task_id', 'sample_id', 'protocol', 'evaluation']}
            db.execute('UPDATE jobs SET result=? WHERE key=?', (json.dumps(result), key))
        with self.assertRaisesRegex(ValueError, 'conflicting Core'):
            self.convert()

    def test_preserve_existing_conversion(self):
        self.output.write_text('previous artifact\n')
        with self.assertRaisesRegex(ValueError, 'no-overwrite'):
            self.convert()
        self.assertEqual(self.output.read_text(), 'previous artifact\n')

    def test_mini170_and_common141_are_explicit_distinct_manifests(self):
        whole, common = self.root / 'mini.json', self.root / 'common.json'
        self.assertEqual(adapter.prepare('mini', whole)['samples'], 170)
        self.assertEqual(adapter.prepare('mini', common, common_mini=True)['samples'], 141)
        self.assertEqual(len(adapter.evaluation.benchmark(whole)['tasks']), 170)
        self.assertNotEqual(adapter.metadata.sha_file(whole), adapter.metadata.sha_file(common))

    def test_core_snapshot_matches_pinned_historical_pack(self):
        pack = adapter.metadata.load(adapter.ROOT / 'benchmark/judge/plugins/core/src/videoeval_core/packs/task-cores.json')
        self.assertEqual(adapter.core_snapshot(pack),
                         (adapter.ROOT / 'benchmark/judge/task-cores.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
