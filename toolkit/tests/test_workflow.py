"""Behavioral tests on retained, tiny synthetic fixtures; no cloud or API calls."""
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import tarfile
import unittest
from omni_data import core
from omni_data.__main__ import generate, validate, preview, export, index_rows

ROOT = Path(__file__).resolve().parents[1]


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = ROOT / 'acceptance' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        cls.work.mkdir(parents=True)
        (cls.work / 'README.md').write_text('Small local reproducible test fixtures, retained for inspection. No production or benchmark data.\n')
        cls.tv, cls.rv = cls.work / 'tv2v', cls.work / 'rv2v'
        generate(cls.tv, 5, 0, example='tv2v')
        generate(cls.rv, 5, 0, example='rv2v')
        print('ACCEPTANCE_DIR=' + str(cls.work), flush=True)

    def clone(self, source, name):
        return Path(shutil.copytree(source, self.work / name))

    def hashes(self, path):
        return {str(f.relative_to(path)): core.digest(f.read_bytes()) for f in path.rglob('*') if f.is_file()}

    def reseal(self, dataset, sample):
        md = core.read_sample(sample)
        md['assets'] = core.file_inventory(sample)
        for a in md.get('reference', {}).get('assets', []):
            a.update(md['assets'][a['path']])
        md['identity']['sample_fingerprint'] = core.fingerprint(md)
        (sample / 'metadata.json').write_bytes(core.canonical(md))
        _, rows = core.samples(dataset, check_index=False)
        (dataset / 'index.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in index_rows(dataset, rows)))

    def test_both_modes_semantic_and_structure(self):
        for mode, path in [('tv2v', self.tv), ('rv2v', self.rv)]:
            result = validate(path, semantic=True, example=mode)
            self.assertEqual((result['samples'], result['semantic']), (5, 'PASS'))

    def test_noop_resume_preserves_every_byte(self):
        before = self.hashes(self.tv)
        result = generate(self.tv, 5, 0, example='tv2v')
        self.assertEqual(result['skipped'], 5)
        self.assertEqual(before, self.hashes(self.tv))

    def test_first_n_extension_matches_fresh_generation(self):
        target = self.work / 'first-n'
        generate(target, 2, 0, example='tv2v')
        before = self.hashes(target / 'samples')
        generate(target, 5, 0, example='tv2v')
        after = self.hashes(target / 'samples')
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        self.assertEqual(after, self.hashes(self.tv / 'samples'))

    def test_changed_configuration_refuses_overwrite(self):
        before = self.hashes(self.tv)
        with self.assertRaisesRegex(ValueError, 'no-overwrite conflict'):
            generate(self.tv, 5, 1, example='tv2v')
        self.assertEqual(before, self.hashes(self.tv))

    def test_missing_file_rejected_then_exactly_restored(self):
        target = self.clone(self.tv, 'missing-target')
        before = self.hashes(target)
        sample = sorted((target / 'samples').iterdir())[0]
        withheld = self.work / 'withheld-target.mp4'
        (sample / 'target_video.mp4').rename(withheld)
        with self.assertRaisesRegex(ValueError, 'inventory/hash'):
            validate(target)
        result = generate(target, 5, 0, example='tv2v', resume_incomplete=True)
        self.assertEqual(result['recovered'], 1)
        self.assertEqual(before, self.hashes(target))

    def test_wrong_target_can_pass_structure_but_not_semantics(self):
        target = self.clone(self.tv, 'wrong-target')
        a, b = sorted((target / 'samples').iterdir())[:2]
        (a / 'target_video.mp4').write_bytes((b / 'target_video.mp4').read_bytes())
        self.reseal(target, a)
        self.assertEqual(validate(target)['structural'], 'PASS')
        with self.assertRaisesRegex(ValueError, 'highlighted shape|moved relative|unrelated content'):
            validate(target, semantic=True, example='tv2v')
        before = self.hashes(target)
        with self.assertRaises(ValueError):
            generate(target, 5, 0, example='tv2v', resume_incomplete=True)
        self.assertEqual(before, self.hashes(target))

    def test_reference_is_conditioning_not_decoration(self):
        target = self.clone(self.rv, 'wrong-reference')
        a, b = sorted((target / 'samples').iterdir())[:2]
        (a / 'reference/selection.png').write_bytes((b / 'reference/selection.png').read_bytes())
        self.reseal(target, a)
        self.assertEqual(validate(target)['structural'], 'PASS')
        with self.assertRaisesRegex(ValueError, 'Reference selection|highlighted shape'):
            validate(target, semantic=True, example='rv2v')

    def test_duplicate_identity_in_index_rejected(self):
        target = self.clone(self.tv, 'duplicate-index')
        path = target / 'index.jsonl'
        path.write_text(path.read_text() + path.read_text().splitlines()[0] + '\n')
        with self.assertRaisesRegex(ValueError, 'duplicate identity'):
            validate(target)

    def test_paths_and_complete_reference_inventory(self):
        target = self.clone(self.rv, 'undeclared-reference')
        sample = sorted((target / 'samples').iterdir())[0]
        (sample / 'reference/extra.txt').write_text('undeclared')
        with self.assertRaisesRegex(ValueError, 'inventory/hash'):
            validate(target)
        with self.assertRaisesRegex(ValueError, 'unsafe relative path'):
            core.safe(sample, '../outside')

    def test_preview_read_export_and_tar_roundtrip(self):
        for name, root in [('tv2v', self.tv), ('rv2v', self.rv)]:
            report = preview(root, self.work / (name + '-preview'))
            self.assertEqual(report['samples'], 5)
            html = Path(report['html']).read_text()
            self.assertIn('data:video/mp4;base64,', html)
            if name == 'rv2v': self.assertIn('data:image/png;base64,', html)
            export(root, self.work / (name + '.jsonl'), 'jsonl')
            records = [json.loads(l) for l in (self.work / (name + '.jsonl')).read_text().splitlines()]
            self.assertEqual(len(records), 5)
            for r in records: self.assertTrue((root / r['input']).is_file())
            export(root, self.work / (name + '.tar'), 'tar')
            with tarfile.open(self.work / (name + '.tar')) as archive:
                for member in archive.getmembers():
                    self.assertFalse(member.name.startswith('/') or '..' in Path(member.name).parts)
                    if member.name != 'index.jsonl':
                        self.assertEqual(archive.extractfile(member).read(), (root / member.name).read_bytes())

    def test_custom_template_is_executable(self):
        template = ROOT.parent / 'pipelines/templates/tv2v/task.py'
        target = self.work / 'custom-template'
        self.assertEqual(generate(target, 5, 7, task_file=template)['samples'], 5)
        self.assertEqual(validate(target, semantic=True, task_file=template)['semantic'], 'PASS')


if __name__ == '__main__':
    unittest.main()
