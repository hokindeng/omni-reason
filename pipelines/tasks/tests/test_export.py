"""Offline regression tests for task export and relocated Markdown links.

Fixtures and exports are retained beneath OMNI_ACCEPTANCE_ROOT, or the system
temporary directory. No source dataset, cloud account or network is required.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export import GITHUB_BLOB, GITHUB_RAW, prepare, rebase_markdown_links


class TaskWorkspaceTests(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('OMNI_ACCEPTANCE_ROOT')
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='task-export-', dir=base))
        self.package = self.root / 'package'
        self.directory = 'pipelines/tasks/tv2v/Task_1'
        self.task = self.package / self.directory
        self.task.mkdir(parents=True)
        self.readme = self.task / 'README.md'
        self.source_root = 'pipelines/Task_1_fixture'
        self.up = '../../../../'

    def rebase(self, text, source=None):
        result, count = rebase_markdown_links(
            text.encode(), self.package, source or self.readme, self.task)
        return result.decode(), count

    def make_package(self, readme=None):
        if readme is None:
            readme = ('# Fixture task\n\n'
                      '[Run](src/main.py#L1)\n\n'
                      f'[Guide]({self.up}docs/first-dataset.md#inputs)\n\n'
                      f'![Example]({self.up}assets/task.png)\n')
        self.readme.write_text(readme)
        source = self.task / 'src/main.py'
        source.parent.mkdir(parents=True)
        source.write_text('print("offline fixture")\n')
        (self.package / 'docs').mkdir()
        (self.package / 'docs/first-dataset.md').write_text('# Inputs\n')
        (self.package / 'assets').mkdir()
        (self.package / 'assets/task.png').write_bytes(b'fixture; not a real image')
        (self.package / 'pipelines/tasks/configuration').mkdir()
        (self.package / 'pipelines/tasks/configuration/schema.json').write_text('{"settings": {}}\n')
        (self.package / 'tools').mkdir()
        metadata = self.package / 'tools/release/metadata'
        metadata.mkdir(parents=True)
        (self.package / 'pipelines/tasks/registry.json').write_text(json.dumps({'rows': [{
            'task_key': 'tv2v:Task_1', 'commit': 'b' * 40,
            'directory': self.directory, 'source_root': self.source_root,
        }]}))
        records = [{'path': path.relative_to(self.package).as_posix(),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in [self.readme, source]]
        (metadata / 'delivery-files.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in records))

    def test_inline_links_and_images_preserve_queries_titles_and_fragments(self):
        original = (f'[Guide]({self.up}docs/first-dataset.md?view=1#inputs "Guide")\n'
                    f'![Figure](<{self.up}assets/figure one.png> "Image")\n'
                    f'[Parentheses]({self.up}docs/name(with-detail).md)\n'
                    f'[Escaped]({self.up}docs/name\\(detail\\).md)\n')
        actual, count = self.rebase(original)
        self.assertEqual(count, 4)
        self.assertIn(f'[Guide]({GITHUB_BLOB}docs/first-dataset.md?view=1#inputs "Guide")', actual)
        self.assertIn(f'![Figure](<{GITHUB_RAW}assets/figure%20one.png> "Image")', actual)
        self.assertIn(f'[Parentheses]({GITHUB_BLOB}docs/name%28with-detail%29.md)', actual)
        self.assertIn(f'[Escaped]({GITHUB_BLOB}docs/name%28detail%29.md)', actual)

    def test_local_external_anchor_and_code_links_are_unchanged(self):
        original = ('[Local](src/main.py#L1)\n[Parent](sub/../README.md)\n'
                    '[Anchor](#inputs)\n[Query](?plain=1#inputs)\n'
                    '[Web](https://example.org/docs)\n[Email](mailto:user@example.org)\n'
                    '![Remote](//example.org/image.png)\n'
                    f'`[Code]({self.up}../outside.md)`\n'
                    f'```markdown\n[Code]({self.up}docs/code.md)\n```\n'
                    f'~~~\n![Code]({self.up}assets/code.png)\n~~~\n'
                    f'    [Indented]({self.up}docs/code.md)\n'
                    f'\\[Escaped]({self.up}docs/code.md)\n')
        self.assertEqual(self.rebase(original), (original, 0))

    def test_reference_links_choose_raw_only_for_images(self):
        original = ('[Read][guide]\n![Look][picture]\n![Collapsed][]\n![Shortcut]\n'
                    f'[guide]: {self.up}docs/guide.md#start "Title"\n'
                    f'[picture]: <{self.up}assets/picture.png>\n'
                    f'[Collapsed]: {self.up}assets/collapsed.png\n'
                    f'[Shortcut]: {self.up}assets/shortcut.png\n'
                    '[local]: src/main.py\n')
        actual, count = self.rebase(original)
        self.assertEqual(count, 4)
        self.assertIn(f'[guide]: {GITHUB_BLOB}docs/guide.md#start "Title"', actual)
        self.assertIn(f'[picture]: <{GITHUB_RAW}assets/picture.png>', actual)
        self.assertIn(f'[Collapsed]: {GITHUB_RAW}assets/collapsed.png', actual)
        self.assertIn(f'[Shortcut]: {GITHUB_RAW}assets/shortcut.png', actual)
        self.assertIn('[local]: src/main.py', actual)

    def test_nested_label_and_nested_task_readme(self):
        nested = self.task / 'src/README.md'
        nested.parent.mkdir()
        actual, count = self.rebase(
            f'[A [nested] label](../{self.up}docs/guide.md)\n[Task](../README.md)\n', nested)
        self.assertEqual(count, 1)
        self.assertIn(f'[A [nested] label]({GITHUB_BLOB}docs/guide.md)', actual)
        self.assertIn('[Task](../README.md)', actual)

    def test_outside_paths_and_encoded_traversal_are_rejected(self):
        for link in [self.up + '../outside.md', '%2e%2e/' * 7 + 'outside.md',
                     str(self.root / 'outside.md')]:
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, 'escapes package'):
                self.rebase(f'[Outside]({link})')

    def test_symlink_escape_is_rejected(self):
        (self.package / 'outside').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'escapes package'):
            self.rebase(f'[Outside]({self.up}outside/private.md)')

    def test_export_preserves_local_files_and_hashes_rewritten_documentation(self):
        self.make_package()
        source_before = self.readme.read_bytes()
        results = [prepare(self.package, 'tv2v:Task_1', {}, self.root / name)
                   for name in ['workspace-one', 'workspace-two']]
        self.assertEqual(results[0]['release_commit'], results[1]['release_commit'])
        for result in results:
            output = Path(result['workspace'])
            task_root = output / 'pipelines/tv2v/Task_1'
            self.assertEqual(Path(result['task_root']), task_root)
            # Task code locates the checkout root at TASK_ROOT.parents[2].
            self.assertEqual(task_root.parents[2], output)
            task_readme = task_root / 'README.md'
            text = task_readme.read_text()
            self.assertIn('[Run](src/main.py#L1)', text)
            self.assertIn(GITHUB_BLOB + 'docs/first-dataset.md#inputs', text)
            self.assertIn(GITHUB_RAW + 'assets/task.png', text)
            self.assertEqual((task_root / 'src/main.py').read_bytes(),
                             (self.task / 'src/main.py').read_bytes())
            self.assertIn('# Fixture task', text)
            self.assertNotRegex(text, r'20\d\d-\d\d-\d\d')
            provenance = json.loads((output / 'SOURCE.json').read_text())
            row = next(r for r in provenance['source_files']
                       if r['workspace_path']=='pipelines/tv2v/Task_1/README.md')
            self.assertEqual(row['documentation_links_rebased'], 2)
            self.assertEqual(row['template_sha256'], hashlib.sha256(source_before).hexdigest())
            self.assertEqual(row['configured_sha256'], hashlib.sha256(task_readme.read_bytes()).hexdigest())
            self.assertFalse(provenance['historical_reproduction'])
            self.assertEqual(subprocess.check_output(['git', '-C', str(output), 'status', '--porcelain']), b'')
            self.assertEqual(subprocess.check_output(['git', '-C', str(output), 'rev-list', '--count', 'HEAD']).strip(), b'1')
        self.assertEqual(self.readme.read_bytes(), source_before)

    def test_unsafe_link_fails_before_creating_export(self):
        self.make_package(f'[Outside]({self.up}../outside.md)\n')
        output = self.root / 'unsafe-workspace'
        with self.assertRaisesRegex(ValueError, 'escapes package'):
            prepare(self.package, 'tv2v:Task_1', {}, output)
        self.assertFalse(output.exists())

    def test_changed_delivery_file_is_not_exported(self):
        self.make_package()
        self.readme.write_text('# Changed after manifest was written\n')
        output = self.root / 'changed-workspace'
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            prepare(self.package, 'tv2v:Task_1', {}, output)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
