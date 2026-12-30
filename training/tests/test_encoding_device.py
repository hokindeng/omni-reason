"""Encoding runs without a GPU: the device follows the host unless chosen."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from omni_reason_training import cli, encoding


class EncodingDeviceTests(unittest.TestCase):
    def selected(self, gpu, **options):
        # raw_rows is the first step after device selection; nothing is loaded.
        with patch.object(torch.cuda, 'is_available', return_value=gpu), \
                patch.object(encoding, 'raw_rows', side_effect=StopIteration), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(StopIteration):
                encoding.encode('train.jsonl', 'assets', 'encoded', **options)
        return output.getvalue().split()[-1]

    def test_device_follows_the_host_and_an_explicit_choice_wins(self):
        self.assertEqual(self.selected(gpu=False), 'cpu')
        self.assertEqual(self.selected(gpu=True), 'cuda')
        self.assertEqual(self.selected(gpu=True, device='cpu'), 'cpu')
        with self.assertRaisesRegex(ValueError, 'available encoding device'):
            self.selected(gpu=False, device='cuda')

    def test_command_line_leaves_the_choice_to_the_host(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(encoding, 'encode') as encode:
            cli.main(['encode', '--manifest', 'm.jsonl', '--assets', 'a',
                      '--output', str(Path(directory)/'out')])
        self.assertEqual(encode.call_args.args[-1], 'auto')


if __name__ == '__main__':
    unittest.main()
