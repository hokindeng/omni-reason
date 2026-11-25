"""Behavioral acceptance for formal compatibility and public delivery paths."""
from pathlib import Path
from datetime import datetime, timezone
from functools import partial
import contextlib
import http.server
import json
import os
import shutil
import subprocess
import threading
import unittest
from omni_data import core, metadata, delivery, evaluation
from omni_data.__main__ import generate


class DeliveryAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ.get('OMNI_ACCEPTANCE_ROOT', 'acceptance')) / ('delivery-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        cls.root.mkdir(parents=True)
        (cls.root / 'README.md').write_text('Retained synthetic compatibility and delivery test fixtures; not paper data.\n')
        cls.tv, cls.rv = cls.root / 'tv', cls.root / 'rv'
        generate(cls.tv, 5, 0, example='tv2v'); generate(cls.rv, 5, 0, example='rv2v')
        cls.repo = cls.root / 'clean-generator'; cls.repo.mkdir()
        (cls.repo / 'README.md').write_text('Synthetic metadata-writer test revision; not historical production.\n')
        for args in [['init', '-q'], ['config', 'user.name', 'Omni test fixture'], ['config', 'user.email', 'fixture@example.invalid'],
                     ['add', 'README.md'], ['commit', '-qm', 'Record synthetic test fixture']]:
            subprocess.run(['git', '-C', str(cls.repo), *args], check=True, capture_output=True)
        cls.commit = subprocess.check_output(['git', '-C', str(cls.repo), 'rev-parse', 'HEAD'], text=True).strip()
        cls.formal = []
        for label, version, source in [('tv11', '1.1', cls.tv), ('tv12', '1.2', cls.tv), ('rv10', '1.0', cls.rv)]:
            original = sorted((source / 'samples').iterdir())[0]
            dev = metadata.load(original / 'metadata.json'); rv = version == '1.0'
            sid = 'Task_900001_compatibility-fixture_000000001'
            out = cls.root / label / sid; out.mkdir(parents=True)
            for rel in dev['assets']:
                p = out / rel; p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(original / rel, p)
            task = {'id': 'Task_900001', 'name': 'compatibility-fixture', 'modality': 'rv2v' if rv else 'v2v'}
            md = {'schema_version': version, 'sample_id': sid, 'task': task,
                  'source': {k: dev['source'][k] for k in ['dataset', 'split', 'sample_id', 'uri']},
                  'media': {role: {k: dev['media'][role][k] for k in metadata.MEDIA} for role in ['input', 'target']}}
            if rv:
                md['reference'] = {'directory': 'reference', 'assets': [
                    {k: a[k] for k in ['path', 'mime_type', 'bytes', 'sha256', 'properties']} for a in dev['reference']['assets']]}
            md['pipeline'] = {'name': 'synthetic-compatibility-fixture', 'version': '1'}
            if version != '1.1': md['pipeline']['commit'] = cls.commit
            md['optional'] = {'fixture': True, 'historical_production': False}
            md['identity'] = {'sample_fingerprint': metadata.fingerprint(md)}
            (out / 'metadata.json').write_text(json.dumps(md, ensure_ascii=False, indent=2) + '\n')
            cls.formal.append(out)
        cls.bench = cls.root / 'benchmark.json'; evaluation.prepare(cls.tv, cls.bench)
        spec = evaluation.benchmark(cls.bench); cls.task = spec['tasks'][0]['task_key']; cls.ids = spec['tasks'][0]['sample_ids']
        cls.outputs = cls.root / 'fixture-outputs'; cls.outputs.mkdir()
        for sid in cls.ids[:4]: shutil.copyfile(cls.tv / 'samples' / sid / 'target_video.mp4', cls.outputs / (sid + '.mp4'))
        cls.states = cls.root / 'states.json'; cls.states.write_text(json.dumps({cls.ids[-1]: 'unsupported'}))
        cls.imported = cls.root / 'import.json'
        evaluation.import_outputs(cls.bench, cls.outputs, cls.imported, 'fixture-copy-target', 'fixture-run', cls.states)
        imports = metadata.load(cls.imported)['rows']; cls.judgments = cls.root / 'judgments.jsonl'
        cls.rows = [{**{k: r[k] for k in ['sample_id', 'task_key', 'model', 'run', 'output_sha256']},
                     'outcome': ['Pass', 'Pass', 'Pass', 'Fail', 'unsupported'][i]} for i, r in enumerate(imports)]
        cls.judgments.write_text(''.join(json.dumps(r) + '\n' for r in cls.rows))
        cls.download = cls.tv / 'download.json'; delivery.download_index(cls.tv, cls.download)

    def test_formal_versions_round_trip(self):
        for source in self.formal:
            before = metadata.sha_file(source / 'metadata.json')
            result = metadata.copy_sample(source, self.root / ('copy-' + source.parent.name))
            self.assertTrue(result['metadata_bytes_preserved'])
            self.assertEqual(before, metadata.sha_file(source / 'metadata.json'))

    def test_first_and_task_selection_preserve_normal_validation(self):
        first = metadata.read_sample(self.tv, first=True)
        self.assertEqual(first['metadata']['sample_id'], sorted((self.tv / 'samples').iterdir())[0].name)
        self.assertEqual(first['prompt'], (Path(first['sample_directory']) / 'prompt.txt').read_text())
        formal = metadata.read_sample(self.formal[1].parent, task='tv2v:Task_900001')
        self.assertEqual(formal['validation']['profile'], 'tv2v/1.2')
        rv = metadata.read_sample(self.formal[2].parent, task='rv2v:Task_900001')
        self.assertEqual(rv['validation']['profile'], 'rv2v/1.0')
        with self.assertRaisesRegex(ValueError, 'No sample found'):
            metadata.read_sample(self.formal[1].parent, task='rv2v:Task_900001')
        with self.assertRaises(ValueError):
            metadata.read_sample(self.tv, task='Task_900001')

    def test_first_does_not_hide_invalid_sample_or_follow_symlink(self):
        broken = self.root / 'first-broken'; broken.mkdir()
        (broken / '000-broken').mkdir(); (broken / '000-broken/metadata.json').write_text('{}')
        shutil.copytree(self.formal[1], broken / self.formal[1].name)
        with self.assertRaises(ValueError):
            metadata.read_sample(broken, first=True)
        linked = self.root / 'linked'; linked.mkdir()
        (linked / 'sample').symlink_to(self.formal[1].resolve(), target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            metadata.read_sample(linked, first=True)
        dangling = self.root / 'dangling'; dangling.mkdir()
        (dangling / 'sample').symlink_to(self.root.resolve() / 'absent-sample', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            metadata.read_sample(dangling, first=True)

    def test_logical_and_content_identity_separate(self):
        md = metadata.load(self.formal[1] / 'metadata.json'); old = metadata.fingerprint(md)
        md['pipeline']['commit'] = '1' * 40; md['media']['input']['width'] += 2
        self.assertEqual(old, metadata.fingerprint(md))
        md['source']['sample_id'] = 'different'; self.assertNotEqual(old, metadata.fingerprint(md))
        rv = metadata.load(self.formal[2] / 'metadata.json'); old = metadata.fingerprint(rv)
        rv['reference']['assets'][0]['sha256'] = '2' * 64
        self.assertNotEqual(old, metadata.fingerprint(rv))

    def test_native_oracle_when_available(self):
        directory = os.environ.get('OMNI_NATIVE_ORACLE_DIR')
        if not directory: self.skipTest('internal pinned native validators are not in the public source package')
        import importlib.util
        for source in self.formal:
            rv = source.parent.name == 'rv10'; path = Path(directory) / ('rv2v.py' if rv else 'tv2v.py')
            spec = importlib.util.spec_from_file_location('native', path); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            md = metadata.load(source / 'metadata.json')
            self.assertEqual(module.compute_sample_fingerprint(md), metadata.fingerprint(md))
            module.validate_metadata(md, sample_id=source.name)
            if rv: module.validate_sample_directory(source)

    def test_formal_writer_actual_clean_revision_and_dirty_refusal(self):
        draft = self.formal[1] / 'metadata.json'; out = self.root / 'new-formal.json'
        result = metadata.write_metadata(draft, out, self.repo)
        self.assertEqual(result['pipeline_commit'], self.commit)
        dirty = self.root / 'dirty-generator'; shutil.copytree(self.repo, dirty)
        (dirty / 'untracked.txt').write_text('changed')
        with self.assertRaises(ValueError): metadata.write_metadata(draft, self.root / 'must-not-write.json', dirty)

    def test_formal_corruption_and_duplicate_json_rejected(self):
        out = self.root / 'broken' / self.formal[2].name; shutil.copytree(self.formal[2], out)
        a = metadata.load(out / 'metadata.json')['reference']['assets'][0]['path']
        with (out / a).open('ab') as handle: handle.write(b'changed')
        with self.assertRaises(ValueError): metadata.read_sample(out)
        dup = self.root / 'duplicate-key.json'; dup.write_text('{"schema_version":"1.2","schema_version":"1.1"}')
        with self.assertRaises(ValueError): metadata.load(dup)
        with self.assertRaises(ValueError): metadata.read_sample(self.formal[0], expected_commit=self.commit)

    def test_selective_transfer_resume_and_reader(self):
        target = self.root / 'downloaded'; plan = delivery.fetch(self.download, target, dry_run=True)
        first = delivery.fetch(self.download, target); second = delivery.fetch(self.download, target)
        self.assertEqual(first['downloaded'], plan['files']); self.assertEqual(second['downloaded'], 0)
        self.assertEqual(len(core.samples(target)[1]), 5)
        with self.assertRaises(ValueError): delivery.fetch(self.download, self.root / 'over-budget', max_bytes=1)

    def test_http_transfer_integrity(self):
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args): pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory=str(self.tv)))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            doc = metadata.load(self.download); doc['files'] = doc['files'][:1]
            f = doc['files'][0]; f['source'] = {'kind': 'https', 'url': f'http://127.0.0.1:{server.server_port}/' + f['path']}
            path = self.root / 'http-manifest.json'; path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError): delivery.fetch(path, self.root / 'http-refused')
            self.assertEqual(delivery.fetch(path, self.root / 'http-accepted', allow_local_http=True)['downloaded'], 1)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_transfer_conflict_traversal_and_access(self):
        doc = metadata.load(self.download); doc['files'] = doc['files'][:2]
        doc['files'][0]['access'] = 'pending'; doc['files'][1]['access'] = 'conditional'
        path = self.root / 'access.json'; path.write_text(json.dumps(doc))
        self.assertEqual(delivery.fetch(path, self.root / 'restricted')['downloaded'], 0)
        self.assertEqual(delivery.fetch(path, self.root / 'restricted', dry_run=True, include_conditional=True)['files'], 1)
        doc['files'][0]['path'] = '../escape'; path.write_text(json.dumps(doc))
        with self.assertRaises(ValueError): delivery.fetch(path, self.root / 'escape-refused')

    def test_wrong_content_not_installed(self):
        doc = metadata.load(self.download); doc['files'] = doc['files'][:1]
        f = doc['files'][0]; f['sha256'] = '0' * 64
        f['source'] = {'kind': 'relative', 'path': 'tv/' + f['path']}
        path = self.root / 'wrong-hash.json'; path.write_text(json.dumps(doc)); target = self.root / 'wrong-hash'
        with self.assertRaises(ValueError): delivery.fetch(path, target)
        self.assertFalse((target / f['path']).exists())

    def test_import_and_core_denominator(self):
        report = evaluation.recompute(self.bench, self.judgments, self.root / 'core-report.json', self.imported)
        self.assertEqual((report['task_pass'], report['task_denominator'], report['sample_slots']), (1, 1, 5))
        self.assertEqual(report['coverage']['unsupported'], 1)
        self.assertEqual(report['output_binding'], 'MATCHED_IMPORT')

    def test_changed_hash_duplicate_and_unsupported_as_fail_rejected(self):
        for label in ['hash', 'duplicate', 'unsupported']:
            rows = [dict(r) for r in self.rows]
            if label == 'hash': rows[0]['output_sha256'] = '0' * 64
            elif label == 'duplicate': rows.append(dict(rows[0]))
            else: rows[-1]['outcome'] = 'Fail'
            path = self.root / (label + '-judgments.jsonl'); path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.assertRaises(ValueError): evaluation.recompute(self.bench, path, self.root / (label + '-report.json'), self.imported)

    def test_missing_judgment_keeps_task_denominator(self):
        path = self.root / 'partial-judgments.jsonl'; path.write_text(json.dumps(self.rows[0]) + '\n')
        report = evaluation.recompute(self.bench, path, self.root / 'partial-report.json', self.imported)
        self.assertEqual((report['task_denominator'], report['task_pass'], report['coverage']['unjudged']), (1, 0, 3))

    def test_task_local_ids_remain_distinct(self):
        spec = {'schema': 'omni-core-benchmark/1', 'benchmark_id': 'task-local-identity-fixture',
                'setting': 'mini', 'threshold': 1, 'tasks': [
                    {'task_key': key, 'sample_ids': ['000001']} for key in ['tv2v:Task_1', 'rv2v:Task_1']]}
        bench = self.root / 'task-local-benchmark.json'; bench.write_text(json.dumps(spec))
        videos = self.root / 'task-local-videos'
        for t in spec['tasks']:
            p = videos / t['task_key'].replace(':', '-') / '000001.mp4'; p.parent.mkdir(parents=True)
            shutil.copyfile(self.outputs / (self.ids[0] + '.mp4'), p)
        imported = self.root / 'task-local-import.json'
        evaluation.import_outputs(bench, videos, imported, 'fixture', 'local-ids')
        rows = [{**r, 'outcome': 'Pass'} for r in metadata.load(imported)['rows']]
        judgments = self.root / 'task-local-judgments.jsonl'; judgments.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        report = evaluation.recompute(bench, judgments, self.root / 'task-local-report.json', imported)
        self.assertEqual((report['task_pass'], report['task_denominator'], report['sample_slots']), (2, 2, 2))


if __name__ == '__main__':
    unittest.main(verbosity=2)
