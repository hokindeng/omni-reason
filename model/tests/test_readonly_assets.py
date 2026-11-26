"""Immutable asset mounts still receive byte verification before inference."""
import errno
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from omni_reason.assets import prepare_assets

class ReadOnlyAssets(unittest.TestCase):
    def test_readonly_verification_cache_is_optional_but_hash_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'data.bin').write_bytes(b'known bytes')
            row={'path':'data.bin','bytes':11,'sha256':hashlib.sha256(b'known bytes').hexdigest()}
            with patch('omni_reason.notices.install'),patch.object(Path,'write_text',side_effect=OSError(errno.EROFS,'read-only')):
                result=prepare_assets(root,[row],'0'*40,offline=True)
                self.assertEqual(result['data.bin'].read_bytes(),b'known bytes')
                (root/'data.bin').write_bytes(b'wrong bytes')
                with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
                    prepare_assets(root,[row],'0'*40,offline=True)

    def test_missing_asset_names_how_to_prepare_it(self):
        with tempfile.TemporaryDirectory() as folder, patch('omni_reason.notices.install'):
            row={'path':'data.bin','bytes':1,'sha256':'0'*64}
            with self.assertRaisesRegex(ValueError,'--download-only --assets'):
                prepare_assets(Path(folder),[row],'0'*40,offline=True)
            with self.assertRaisesRegex(ValueError,'Run without --offline'):
                prepare_assets(Path(folder),[row],'0'*40,offline=True,missing_hint='Run without --offline to download.')

if __name__=='__main__':unittest.main()
