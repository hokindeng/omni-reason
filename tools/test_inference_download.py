"""Test exact model/task media selection, coverage and download preservation."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'toolkit'))
from omni_data import inference, remote, selection

class Body(io.BytesIO):
    def iter_chunks(self, size):
        yield from iter(lambda: self.read(size), b'')

class Store:
    def __init__(self): self.objects = {}; self.calls = []
    def put(self, key, raw): self.objects[key] = raw; return {'version_id': 'v1', 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    def head_object(self, **kw):
        self.calls.append(('HEAD', kw)); return {'ContentLength': len(self.objects[kw['Key']]), 'ETag': '"etag"', 'VersionId': 'v1'}
    def get_object(self, **kw):
        self.calls.append(('GET', kw)); raw = self.objects[kw['Key']]; total = len(raw)
        result = {'VersionId': 'v1', 'ETag': '"etag"'}
        if kw.get('Range'):
            start, end = map(int, kw['Range'][6:].split('-')); raw = raw[start:end + 1]
            result['ContentRange'] = f'bytes {start}-{end}/{total}'
        result.update(Body=Body(raw), ContentLength=len(raw)); return result
    def json(self, key, doc): return self.put(key, json.dumps(doc).encode())

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name); self.s = Store(); self.groups = []
        for model in ['model-a', 'model-b']:
            rows = []
            for task in ['tv2v:Task_1', 'rv2v:Task_2', 'tv2v:Task_3']:
                count = 0 if task.endswith('3') else 1
                prefix = f'inference/mini/{model}/' + task.replace(':', '/') + '/'
                payload = (model + task).encode(); path = prefix + '000001/output.mp4'
                digest = hashlib.sha256(payload).hexdigest()
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode='w') as tar:
                    info = tarfile.TarInfo(path); info.size = len(payload); tar.addfile(info, io.BytesIO(payload))
                archive = buf.getvalue(); key = prefix + 'tasks.tar'; self.s.put(key, archive)
                f = {'path': '.omni-packages/' + key, 'bytes': len(archive), 'sha256': hashlib.sha256(archive).hexdigest(),
                     'source': {'bucket': 'b', 'key': key, 'version_id': 'v1'},
                     'members': [{'path': path, 'bytes': len(payload), 'sha256': digest}]}
                doc = {'schema': 'omni-inference-task/1', 'split': 'mini', 'model': model, 'task_key': task,
                       'samples': count, 'expected_samples': 1, 'outputs': [{'path': path}] if count else [],
                       'missing': [] if count else [{'sample_id': '000001', 'status': 'not_in_common141_view'}],
                       'files': [f] if count else []}
                mk = prefix + 'download.json'; identity = self.s.json(mk, doc)
                rows.append({'task_key': task, 'bytes': len(archive) if count else 0,
                             'manifest_uri': 's3://b/' + mk, 'manifest_identity': identity})
            ck = f'inference/mini/{model}/task-downloads.json'
            identity = self.s.json(ck, {'schema': 'omni-task-catalog/1', 'kind': 'inference', 'split': 'mini', 'model': model, 'tasks': rows})
            self.groups.append({'model': model, 'split': 'mini', 'manifest_uri': 's3://b/' + ck, 'manifest_identity': identity})
        self.s.json('inference/task-downloads.json', {'schema': 'omni-inference-task-directory/1', 'groups': self.groups})
        self.patch = mock.patch.object(remote, 'client', return_value=self.s); self.patch.start(); self.addCleanup(self.patch.stop)
        self.args = dict(output=self.output, task=['tv2v:Task_1'], model=['model-a'], release_root='s3://b/')
    def media_requests(self): return [kw for op, kw in self.s.calls if op == 'GET' and kw['Key'].endswith('.tar')]
    def test_only_requested_task_and_model_downloaded_and_extracted(self):
        r = inference.download(**self.args, execute=True)
        self.assertEqual(r['samples'], 1); self.assertEqual(len(self.media_requests()), 1)
        self.assertIn('/model-a/tv2v/Task_1/', self.media_requests()[0]['Key'])
        self.assertEqual(len(list(self.output.rglob('output.mp4'))), 1)
    def test_preview_does_not_fetch_media(self):
        r = inference.download(**self.args); self.assertEqual(r['mode'], 'preview'); self.assertEqual(self.media_requests(), [])
    def test_multiple_models_use_separate_paths(self):
        r = inference.download(**{**self.args, 'model': ['model-a', 'model-b']}, execute=True)
        self.assertEqual(r['samples'], 2); self.assertEqual(len(list(self.output.rglob('output.mp4'))), 2)
    def test_repeat_has_zero_media_gets(self):
        inference.download(**self.args, execute=True); self.s.calls.clear()
        r = inference.download(**self.args, execute=True)
        self.assertEqual(r['network_media_bytes'], 0); self.assertEqual(self.media_requests(), [])
    def test_missing_output_stays_missing_without_video_download(self):
        r = inference.download(**{**self.args, 'task': ['tv2v:Task_3']}, execute=True)
        self.assertEqual((r['samples'], r['expected_samples'], r['missing_samples']), (0, 1, 1))
        self.assertEqual(self.media_requests(), []); self.assertEqual(list(self.output.rglob('output.mp4')), [])
    def test_invalid_model_task_and_budget_reject_before_media(self):
        for override in [{'model': None}, {'model': ['unknown']}, {'task': ['Task_1']}, {'max_bytes': 1}]:
            with self.assertRaises(ValueError): inference.download(**{**self.args, **override}, execute=True)
        self.assertEqual(self.media_requests(), [])
    def test_existing_output_conflict_preserved(self):
        p = self.output / 'inference/mini/model-a/tv2v/Task_1/000001/output.mp4'; p.parent.mkdir(parents=True); p.write_bytes(b'user')
        with self.assertRaisesRegex(ValueError, 'preserved'): inference.download(**self.args, execute=True)
        self.assertEqual(p.read_bytes(), b'user')
    def test_foreign_member_rejected_before_media(self):
        read = selection.read
        def bad(s, uri, expected=None):
            doc = copy.deepcopy(read(s, uri, expected))
            if doc.get('schema') == 'omni-inference-task/1': doc['files'][0]['members'][0]['path'] = 'inference/mini/model-b/wrong/output.mp4'
            return doc
        with mock.patch.object(selection, 'read', side_effect=bad), self.assertRaisesRegex(ValueError, 'escapes'):
            inference.download(**self.args, execute=True)
        self.assertEqual(self.media_requests(), [])
    def test_model_listing_needs_no_selection(self):
        r = inference.tasks(release_root='s3://b/'); self.assertEqual(len(r['models']), 2)
        self.assertEqual(self.media_requests(), [])
    def test_cli_dispatch_supports_repeatable_models(self):
        from omni_data import __main__ as cli
        with mock.patch.object(inference, 'download', return_value={}) as call, contextlib.redirect_stdout(io.StringIO()):
            cli.main(['download-outputs', '--model', 'model-a', '--model', 'model-b', '--task', 'tv2v:Task_1', '--output', str(self.output)])
        self.assertEqual(call.call_args.kwargs['model'], ['model-a', 'model-b'])

if __name__ == '__main__': unittest.main()
