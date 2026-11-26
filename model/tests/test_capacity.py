"""Over-budget requests fail at validation, before any model loads (CPU only)."""
import contextlib
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from omni_reason import cli, media_plan
from omni_reason.media_plan import check_capacity, packed_tokens
from omni_reason.neuron import conditioning
from omni_reason.neuron.engine import Engine
from omni_reason.neuron.runner import validate_case
from omni_reason.pipeline import OmniReasonPipeline
from omni_reason._vendor.reason.data import media, packing
from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType


def packer_length(frames, height, width, sources, references, null_ref=(8, 14), **windows):
    plan = media_plan.media_plan(frames, **windows)
    lat = lambda n: (n - 1) // 8 + 1
    shape = lambda n: torch.zeros(1, n, height // 32, width // 32)
    conditions = [Condition(shape(1 if Path(x).suffix.lower() in media._IMAGE_EXT
                                  else lat(plan['reference']['num_frames'])),
                            role=RoleType.REF, alignment=AlignmentType.UNALIGNED) for x in references]
    conditions += [Condition(shape(lat(plan['source']['num_frames'])), role=RoleType.SOURCE,
                             alignment=AlignmentType.ALIGNED) for _ in sources]
    return packing.natural_length(shape(lat(frames)), conditions, null_ref=null_ref)


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        for name in ('x.mp4', 'y.mp4', 'z.png'):
            (self.root / name).write_bytes(b'media')

    def tearDown(self):
        self.directory.cleanup()

    def case(self, **kwargs):
        return {'id': 'task', 'prompt': 'Segment it', 'sources': [str(self.root / 'x.mp4')],
                'references': [], 'frames': 25, 'height': 256, 'width': 448, 'fps': 24,
                'seed': 42, 'steps': 50, 'cfg': 1.5, **kwargs}

    def test_torch_free_constants_match_the_packer_and_pipeline(self):
        self.assertEqual(media_plan.IMAGE_EXTENSIONS, media._IMAGE_EXT)
        self.assertEqual(media_plan.ROLE_POSITIONS, packing.N_ROLE_POSITIONS)
        defaults = inspect.signature(OmniReasonPipeline.__init__).parameters
        for key, value in media_plan.RELEASED_PACKING.items():
            default = defaults[key].default
            self.assertEqual(list(default) if isinstance(value, list) else default, value)

    def test_token_count_matches_packer_natural_length(self):
        for frames, h, w, sources, refs, windows in [
                (97, 256, 448, ['x.mp4'], ['y.mp4'], {}),
                (49, 256, 448, ['x.mp4'], ['z.png'], {}),
                (25, 512, 768, ['x.mp4', 'x.mp4'], [], {}),
                (97, 256, 448, ['x.mp4'], ['y.mp4', 'z.png'], dict(source_frames=25, reference_frames=9))]:
            with self.subTest(frames=frames, refs=refs):
                self.assertEqual(packed_tokens(frames, h, w, sources, refs, **windows),
                                 packer_length(frames, h, w, sources, refs, **windows))

    def test_validate_case_rejects_requests_beyond_the_largest_bucket(self):
        with self.assertRaisesRegex(ValueError, '4368 tokens.*at most 3696'):
            validate_case(self.case(frames=97, references=[str(self.root / 'y.mp4')]))
        with self.assertRaisesRegex(ValueError, 'at most 2704'):
            validate_case(self.case(frames=97, references=[str(self.root / 'y.mp4')]),
                          {'pad_to_buckets': [1008, 2704]})
        with self.assertRaisesRegex(ValueError, 'At most 4 inputs'):
            validate_case(self.case(sources=[str(self.root / 'x.mp4')] * 5))
        with self.assertRaisesRegex(ValueError, 'At most 4 references'):
            validate_case(self.case(references=[str(self.root / 'z.png')] * 5))
        # The shipped benchmark cases still fit: 97-frame robot, image-reference colorization.
        validate_case(self.case(frames=97))
        validate_case(self.case(frames=49, references=[str(self.root / 'z.png')]))
        self.assertEqual(check_capacity(97, 256, 448, ['x'], ['y.mp4'], {'pad_to_buckets': [], 'pad_to': 0}), 4368)

    def test_dry_run_rejects_an_over_budget_request(self):
        args = ['--source', str(self.root / 'x.mp4'), '--ref', str(self.root / 'y.mp4'), '--prompt', 'Segment it',
                '--frames', '97', '--dry-run', '--output', str(self.root / 'answer')]
        for backend in ('cuda', 'trainium'):
            with self.subTest(backend=backend), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(cli.main(args + ['--backend', backend]), 2)
                self.assertIn('4368 tokens', error.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args[:6] + ['--frames', '49', '--dry-run', '--output', str(self.root / 'a')]), 0)

    def test_conditioner_reports_a_failed_request_and_keeps_serving(self):
        control = self.root / 'control'
        jobs = self.root / 'jobs'
        for number, work in [(1, jobs / 'bad'), (2, jobs / 'good')]:
            work.mkdir(parents=True)
            (control / 'commands').mkdir(parents=True, exist_ok=True)
            (control / 'commands' / f'{number:08d}.json').write_text(json.dumps({'work': str(work)}))
        (control / 'commands' / '00000003.json').write_text('{"stop": true}')
        model = Mock(cache_size=4)
        model.prepare.side_effect = [ValueError('too long'), None]
        with patch.object(conditioning, 'Conditioner', return_value=model), \
                patch.object(sys, 'argv', ['conditioning', '--assets', str(self.root), '--control', str(control)]):
            conditioning.main()
        bad = json.loads((control / 'results/00000001.json').read_text())
        good = json.loads((control / 'results/00000002.json').read_text())
        self.assertEqual((bad['ok'], bad['error']), (False, 'ValueError: too long'))
        self.assertTrue(good['ok'])

    def test_engine_raises_a_conditioning_rejection(self):
        assets = self.root / 'assets'
        assets.mkdir()
        (assets / 'model_index.json').write_text(json.dumps(media_plan.RELEASED_PACKING))
        engine = object.__new__(Engine)
        engine.assets, engine.home, engine.number = assets, self.root / 'session', 0
        engine.control, engine.condition_control = self.root / 'sampling', self.root / 'conditioning'
        (engine.home / 'jobs').mkdir(parents=True)
        engine.process = Mock(); engine.process.poll.return_value = None
        engine.prepare_process = Mock(); engine.prepare_process.poll.return_value = None
        with patch.object(Engine, 'wait', return_value={'ok': False, 'error': 'ValueError: too long'}) as wait:
            with self.assertRaisesRegex(ValueError, 'too long'):
                engine._run(self.case())
        wait.assert_called_once()
        with self.assertRaisesRegex(ValueError, '4368 tokens'):
            engine._run(self.case(frames=97, references=[str(self.root / 'y.mp4')]))

    def test_engine_timeouts_come_from_the_environment(self):
        from omni_reason.neuron.engine import timeout
        with patch.dict('os.environ', {'OMNI_NEURON_REQUEST_TIMEOUT': '7200'}):
            self.assertEqual(timeout('OMNI_NEURON_REQUEST_TIMEOUT', 3600), 7200)
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(timeout('OMNI_NEURON_CONDITION_TIMEOUT', 900), 900)
        with patch.dict('os.environ', {'OMNI_NEURON_CONDITION_TIMEOUT': '0'}), self.assertRaises(ValueError):
            timeout('OMNI_NEURON_CONDITION_TIMEOUT', 900)


if __name__ == '__main__':
    unittest.main()
