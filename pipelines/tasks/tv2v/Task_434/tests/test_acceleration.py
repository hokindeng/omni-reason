from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import threading
import time
import numpy as np
from src.pipeline import generation as g


class AccelerationTests(TestCase):
    def test_exact_palette_matches_reference_including_duplicate_and_unknown_colors(self):
        rng = np.random.default_rng(434)
        palette = np.asarray(g.VIL_PALETTE_COLORS, dtype=np.uint8)
        colors = np.concatenate([palette, rng.integers(0, 256, (20000, 3), dtype=np.uint8)])
        for frames in [colors, colors[::-1], colors.reshape(1, 1, -1, 3)]:
            expected = np.full(frames.shape[:-1], -1, np.int16)
            for index, color in enumerate(palette):
                expected[np.all(frames == color, axis=-1) & (expected < 0)] = index
            np.testing.assert_array_equal(g._exact_palette_classes(frames), expected)
        self.assertEqual(int(g._exact_palette_classes(palette)[1]), 0)
        self.assertEqual(int(g._exact_palette_classes(np.array([[77, 77, 78]], np.uint8))[0]), -1)

    def test_parallel_map_is_bounded_and_ordered(self):
        active = peak = 0
        lock = threading.Lock()
        def work(i):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.003 * (4 - i % 4))
            with lock:
                active -= 1
            return i
        self.assertEqual(list(g._ordered_parallel_map(work, range(13), 3)), list(range(13)))
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 3)
        self.assertEqual(active, 0)

    def test_parallel_failure_waits_for_active_work_before_releasing_snapshot(self):
        active = set()
        lock = threading.Lock()
        def work(i):
            with lock:
                active.add(i)
            try:
                if i == 0:
                    time.sleep(0.005)
                    raise ValueError('injected')
                time.sleep(0.02)
            finally:
                with lock:
                    active.remove(i)
        with self.assertRaisesRegex(ValueError, 'injected'):
            list(g._ordered_parallel_map(work, range(20), 3))
        self.assertEqual(active, set())

    def test_parallel_full_retains_preflight_resume_and_canonical_inventory(self):
        candidates = tuple({'ordinal': i, 'sample_id': f'sample-{i}'} for i in range(7))
        publication = SimpleNamespace(candidates=candidates, audit={'manifest_sha256': 'b'*64}, render_contract_sha256='c'*64)
        snapshot = SimpleNamespace(entries={}, inventory_sha256='d'*64, acquisition_receipt_sha256='e'*64)
        live = False
        @contextmanager
        def opened(*args, **kwargs):
            nonlocal live
            live = True
            try:
                yield snapshot
            finally:
                live = False
        existing = set()
        lock = threading.Lock()
        def write(row, *args, **kwargs):
            self.assertTrue(live)
            kwargs['observed_file_inventory'].update({n: {'bytes': 1, 'sha256': 'f'*64} for n in g.REQUIRED_SAMPLE_FILES})
            with lock:
                status = 'skipped' if row['ordinal'] in existing else 'written'
                existing.add(row['ordinal'])
            return status, Path(row['sample_id'])
        with mock.patch.object(g, 'verify_manifest_publication', return_value=publication), mock.patch.object(g, 'open_verified_source_snapshot', side_effect=opened), mock.patch.object(g, 'scan_candidate_sources', return_value={'candidate_count': 7}) as scan, mock.patch.object(g, 'read_candidate_arrays', return_value=object()), mock.patch.object(g, 'render_candidate', return_value=(object(), object())), mock.patch.object(g, 'write_rendered_sample', side_effect=write), mock.patch.object(g, '_vil_class_lookup'):
            args = [Path(n) for n in ('manifest', 'audit', 'dataset', 'output', 'inventory')]
            serial = g.generate_from_manifest_publication(*args, commit='a'*40, full_generation=True)
            parallel = g.generate_from_manifest_publication(*args, commit='a'*40, full_generation=True, workers=3)
        self.assertEqual(serial['written'], 7)
        self.assertEqual(parallel['skipped'], 7)
        for field in ('sample_ids', 'output_inventory', 'output_inventory_sha256', 'source_preflight'):
            self.assertEqual(serial[field], parallel[field])
        self.assertEqual(scan.call_count, 2)
        self.assertEqual(scan.call_args.args[0], candidates)
        self.assertFalse(live)

    def test_invalid_workers_rejected_before_source_access(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(g.GenerationError, 'positive integer'):
                g.generate_from_manifest_publication(*[Path('unused')]*5, commit='a'*40, workers=value)
