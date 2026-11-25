"""Reader-facing storage diagnostics and toolkit entry points; no live credentials."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'toolkit'))
from omni_data import inference, remote, __main__ as cli


class AccessTests(unittest.TestCase):
    def test_provider_messages_are_not_echoed(self):
        class Error(Exception):
            response = {'Error': {'Code': 'AccessDenied', 'Message': 'PRIVATE_PROVIDER_DETAIL'}}
        result = remote.storage_error(Error(), 's3://bucket/key')
        self.assertNotIn('PRIVATE_PROVIDER_DETAIL', str(result))
        self.assertEqual(result.code, 'AccessDenied')

    def test_credential_cases_have_actionable_messages(self):
        for name, expected in [('NoCredentialsError', 'Configure'), ('ExpiredToken', 'Refresh'), ('NoSuchVersion', 'unavailable')]:
            error = type(name, (Exception,), {})()
            self.assertIn(expected, str(remote.storage_error(error)))

    def test_access_failure_is_structured_and_nonzero(self):
        output = io.StringIO()
        with patch.object(inference, 'tasks', side_effect=remote.StorageError('AccessDenied', 'Request access', 's3://b/k')), \
             contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as caught:
            cli.main(['outputs', '--model', 'm'])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(json.loads(output.getvalue())['code'], 'AccessDenied')

    def test_help_and_local_commands_need_no_installed_packages(self):
        for argv in (['--help'], ['doctor'], ['read-sample', '--help']):
            result = subprocess.run([sys.executable, '-S', str(ROOT / 'toolkit/run.py'), *argv], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        # Data and Benchmark samples are downloaded with the omni-reason command.
        for argv in (['tasks'], ['download', '--task', 'tv2v:Task_1', '--output', 'x']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop: cli.main(argv)
            self.assertEqual(stop.exception.code, 2)


if __name__ == '__main__': unittest.main()
