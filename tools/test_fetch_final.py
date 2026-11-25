"""Behavioral checks for immutable downloads; no network or user data required."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import fetch_final


class Body(io.BytesIO):
    def iter_chunks(self, size):
        for block in iter(lambda: self.read(size), b''):
            yield block


class Source:
    def __init__(self):
        self.calls = []; self.version = 'v1'; self.raw = b'original'

    def get_object(self, **request):
        self.calls.append(request)
        return {'Body': Body(self.raw), 'VersionId': self.version,
                'ContentLength': len(self.raw), 'ETag': '"expected-etag"'}


class ImmutableDownload(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.client = Source()
        self.record = {'path': 'sample', 'files': {'metadata.json': {
            'version_id': 'v1', 'bytes': 8, 'etag': 'expected-etag'}}}
        self.manifest = {'schema': 'omni-final-task/1', 'task_key': 'test:Task_1',
                         'source': {'bucket': 'example', 'prefix': 'final/'}, 'parts': []}
        self.write_manifest()

    def write_manifest(self):
        raw = gzip.compress((json.dumps(self.record) + '\n').encode())
        (self.root / 'part.gz').write_bytes(raw)
        self.manifest['parts'] = [{'path': 'part.gz', 'bytes': len(raw), 'sha256': fetch_final.digest(raw)}]
        self.path = self.root / 'manifest.json'; self.path.write_text(json.dumps(self.manifest))

    def run_fetch(self, execute=True):
        return fetch_final.run(self.path, self.root / 'out', 1, execute, client=self.client)

    def test_preview_has_no_media_download_or_output(self):
        result = self.run_fetch(False); self.assertEqual(self.client.calls, [])
        self.assertEqual(result['first_sample'], str(self.root / 'out/sample'))
        self.assertFalse((self.root / 'out').exists())

    def test_exact_version_and_verified_resume(self):
        self.run_fetch(); self.run_fetch()
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.client.calls[0]['VersionId'], 'v1')
        self.assertEqual({p.name for p in (self.root / 'out/sample').iterdir()}, {'metadata.json'})

    def test_wrong_version_cannot_fall_back_to_latest(self):
        self.client.version = 'v2'
        with self.assertRaises(ValueError): self.run_fetch()
        self.assertEqual(len(self.client.calls), 1)
        self.assertFalse((self.root / 'out/sample/metadata.json').exists())

    def test_bad_index_rejected_before_media_access(self):
        self.manifest['parts'][0]['sha256'] = '0' * 64
        self.path.write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError): self.run_fetch()
        self.assertEqual(self.client.calls, [])

    def test_changed_output_is_preserved(self):
        self.run_fetch(); target = self.root / 'out/sample/metadata.json'
        target.write_bytes(b'user change')
        with self.assertRaises(ValueError): self.run_fetch()
        self.assertEqual(target.read_bytes(), b'user change')

    def test_sample_path_escape_rejected(self):
        self.record['path'] = '../outside'; self.write_manifest()
        with self.assertRaises(ValueError): self.run_fetch()
        self.assertEqual(self.client.calls, [])

    def test_verified_metadata_overlay(self):
        replacement = '{"width":360}\n'
        overlay = {'path': 'sample', 'original_sha256': fetch_final.digest(b'original'),
                   'sha256': fetch_final.digest(replacement.encode()), 'content': replacement}
        raw = gzip.compress((json.dumps(overlay) + '\n').encode())
        (self.root / 'overlay.gz').write_bytes(raw)
        self.manifest['metadata_overlay'] = {'path': 'overlay.gz', 'bytes': len(raw), 'sha256': fetch_final.digest(raw)}
        self.write_manifest(); self.run_fetch(); self.run_fetch()
        self.assertEqual((self.root / 'out/sample/metadata.json').read_text(), replacement)


if __name__ == '__main__':
    unittest.main()
