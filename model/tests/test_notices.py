"""Distribution metadata accompanies models without touching model tensors."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from omni_reason import notices, assets


class NoticeTests(unittest.TestCase):
    def test_distribution_agreements_do_not_change_runtime_identity(self):
        runtime=assets.model_files()
        self.assertEqual(len(runtime),27)
        self.assertEqual(sum(r['bytes'] for r in runtime),56040245137)
        distribution=assets.resource('assets.json')['files']
        agreed={r['path']:r for r in distribution if r.get('role')=='notice'}
        self.assertEqual(len(agreed),5)
        for row,_ in notices.files():
            self.assertEqual(agreed[row['path']]['sha256'],row['sha256'])

    def test_offline_asset_preparation_carries_and_reuses_notices(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);payload=b'unchanged weights';(root/'weights').write_bytes(payload)
            row={'path':'weights','bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
            with patch.object(assets,'download_file',side_effect=AssertionError('Offline')):
                assets.prepare_assets(root,[row],None,offline=True)
            before={p.name:p.stat().st_mtime_ns for p in (root/'licenses').iterdir()}
            notices.install(root)
            self.assertEqual(before,{p.name:p.stat().st_mtime_ns for p in (root/'licenses').iterdir()})
            self.assertEqual((root/'weights').read_bytes(),payload)
            self.assertIn('Gemma is provided under', (root/'NOTICE').read_text())
            self.assertIn('Attachment A',(root/'licenses/LICENSE-LTX.txt').read_text())

    def test_conflicting_notice_is_preserved_before_any_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'NOTICE').write_text('User-owned notice')
            with self.assertRaisesRegex(ValueError,'Existing component notice differs'):
                notices.install(root)
            self.assertEqual((root/'NOTICE').read_text(),'User-owned notice')
            self.assertFalse((root/'licenses').exists())

    def test_corrupt_bundled_notice_cannot_be_distributed(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('omni_reason.notices.hashlib.sha256') as sha:
                sha.return_value.hexdigest.return_value='0'*64
                with self.assertRaisesRegex(ValueError,'Bundled component notice differs'):
                    notices.install(d)
            self.assertEqual(list(Path(d).iterdir()),[])


if __name__=='__main__':unittest.main()
