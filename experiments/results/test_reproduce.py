"""Failure and reuse guarantees for the public reproduction entry."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
import reproduce

class Reproduction(unittest.TestCase):
    def test_checked_in_inputs_match_reproduction_manifest(self):
        root = Path(__file__).resolve().parent
        manifest = json.loads((root / 'manifest.json').read_text())
        optional = {row['path'] for row in json.loads(
            (reproduce.ROOT / 'tools/release/source-resources.json').read_text())['files']}
        for name, expected in manifest['files'].items():
            with self.subTest(input=name):
                path = root / name
                if path.is_file():
                    raw = path.read_bytes()
                    self.assertEqual(len(raw), expected['bytes'])
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), expected['sha256'])
                else:
                    self.assertIn('experiments/results/' + name, optional)

    def test_wrong_archive_is_rejected_before_extracting(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);archive=root/'wrong.tar.gz';archive.write_bytes(b'not a results archive')
            with self.assertRaisesRegex(ValueError,'Expected the paper-results archive'):
                reproduce.run(root/'output',archive=archive)
            self.assertFalse((root/'output/inputs').exists())

    def test_output_symlink_cannot_redirect_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);target=root/'target';target.mkdir();link=root/'link';link.symlink_to(target,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'symlinks'):
                reproduce.run(link/'result')
            self.assertEqual(list(target.iterdir()),[])

    def test_shipped_archive_reproduces_without_download(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(reproduce.delivery,'fetch') as fetch:
                result=reproduce.run(Path(temp)/'output')
            fetch.assert_not_called()
            self.assertEqual(result['status'],'PASS_OFFLINE_NUMERIC_AGGREGATION')

    def test_conflicting_download_identity_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);identity=root/'download.json';identity.write_text('user data')
            with patch.object(reproduce,'SHIPPED',root/'absent.tar.gz'), patch.object(reproduce.delivery,'fetch') as fetch:
                with self.assertRaisesRegex(ValueError,'no-overwrite conflict'):
                    reproduce.run(root)
                fetch.assert_not_called()
            self.assertEqual(identity.read_text(),'user data')

if __name__=='__main__':
    unittest.main()
