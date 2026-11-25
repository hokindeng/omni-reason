#!/usr/bin/env python3
"""Synthetic behavioral tests; they never qualify as real Gate B evidence."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import hashlib
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image
from pipeline.tracks import select_legacy_tracks, enumerate_windows, annotation_arrays, query_candidate, canonical_sample_id
from pipeline.render import draw_tracks
from pipeline.source import VerifiedParts, member_kind
from test_camera_motion import MotionTests


class TrackTests(unittest.TestCase):
    def data(self, frames=81, points=70):
        xy = np.zeros((frames, points, 2), dtype=np.float32)
        xy[..., 0] = np.arange(points) + 10
        xy[..., 1] = 20
        return {'trajs_2d': xy, 'visibs': np.ones((frames, points), bool), 'valids': np.ones((frames, points), bool)}

    def test_priority_and_ties(self):
        data = self.data()
        mask = data['visibs']; mask[30:40, 65:] = False
        ids, eligible, reappearing = select_legacy_tracks(data['trajs_2d'], mask)
        self.assertEqual(ids[:5], [65, 69, 67, 66, 68])
        self.assertEqual((len(set(ids)), eligible, reappearing), (64, 70, 5))

    def test_frame_gates_and_no_short_tail_padding(self):
        data = self.data(frames=170)
        data['visibs'][100, :] = False
        windows = list(enumerate_windows(data, range(170), 100, 100, 'test', 'synthetic'))
        self.assertEqual([w['start'] for w in windows], [0, 81])
        self.assertEqual([w['reason'] for w in windows], ['accepted', 'empty_target_frame_after_selection'])
        with self.assertRaisesRegex(ValueError, 'bijection'):
            list(enumerate_windows(data, list(range(169)), 100, 100, 'test', 'synthetic'))

    def test_invalid_nonfinite_and_insufficient_tracks(self):
        data = self.data(points=65)
        data['trajs_2d'][0, 0] = np.nan
        data['valids'][:, 1] = False
        window = next(enumerate_windows(data, range(81), 100, 100, 'test', 'synthetic'))
        self.assertEqual(window['reason'], 'fewer_than_64_eligible_tracks')
        self.assertEqual(window['eligible_tracks'], 63)

    def test_unknown_visibility_flags_fail_closed(self):
        data = self.data()
        data['visibs'] = data['visibs'].astype(np.int8)
        data['visibs'][0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'unknown v1.2'):
            next(enumerate_windows(data, range(81), 100, 100, 'test', 'synthetic'))

    def test_occlusion_hides_point_and_entire_trail(self):
        image = Image.new('RGB', (80, 60), 'black')
        xy = np.array([[[10., 20.]], [[20., 20.]], [[30., 20.]], [[40., 20.]], [[50., 20.]]])
        mask = np.array([[True], [True], [False], [True], [True]])
        hidden = draw_tracks(image, xy, mask, [9], 2)
        restored = draw_tracks(image, xy, mask, [9], 3)
        self.assertEqual(hidden.tobytes(), image.tobytes())
        self.assertEqual(restored.getpixel((20, 20)), (0, 0, 0))
        self.assertEqual(restored.getpixel((30, 20)), (0, 0, 0))
        self.assertNotEqual(restored.getpixel((40, 20)), (0, 0, 0))
        visible = draw_tracks(image, xy, mask, [9], 4)
        self.assertNotEqual(visible.getpixel((43, 20)), (0, 0, 0))

    def test_fortran_arrays_and_pickle_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self.data()
            path = root / 'anno.npz'
            np.savez_compressed(path, **{k: np.asfortranarray(v) for k, v in data.items()})
            with annotation_arrays(path, root / 'arrays') as actual:
                self.assertTrue(actual['trajs_2d'].flags.f_contiguous)
                self.assertEqual(next(enumerate_windows(actual, range(81), 100, 100, 'test', 'synthetic'))['reason'], 'accepted')
            self.assertFalse((root / 'arrays').exists())
            np.savez(path, trajs_2d=np.array([object()], dtype=object), visibs=np.ones((1, 1)), valids=np.ones((1, 1)))
            with self.assertRaises(ValueError):
                with annotation_arrays(path, root / 'bad-arrays'):
                    self.fail('unsafe annotation accepted')
            self.assertFalse((root / 'bad-arrays').exists())

    def test_physical_multipart_hashes_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths, records = [], []
            for i, body in enumerate([b'part-one', b'part-two']):
                path = Path(temporary) / str(i); path.write_bytes(body); paths.append(path)
                records.append({'key': str(i), 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()})
            with VerifiedParts(paths, records) as parts, io.BufferedReader(parts) as joined:
                self.assertEqual(joined.read(), b'part-onepart-two')
                self.assertEqual(len(parts.completed), 2)
            paths[1].write_bytes(b'corrupt!')
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                with VerifiedParts(paths, records) as parts, io.BufferedReader(parts) as joined:
                    joined.read()

    def test_metadata_identity_and_canonical_profile(self):
        from types import SimpleNamespace
        import copy
        from pipeline.pipeline import metadata_for
        from core.base import compute_sample_fingerprint, validate_metadata
        frames = {str(i): 'test/seq/rgbs/rgb_%05d.jpg' % i for i in range(81)}
        members = [{'member': name, 'size': 1, 'sha256': 'a' * 64} for name in frames.values()]
        source = SimpleNamespace(indices={'test': {'seq': {'rgb': frames, 'sizes': [[960, 540]],
            'annotation': [{'member': 'test/seq/anno.npz', 'sha256': 'b' * 64}]}}},
            frozen={'splits': {'test': {'bucket': '__OMNI_TV2V_BUCKET__', 'key': 'raw/test/binding.json'}}},
            sequence_members=lambda split, sequence: members)
        candidate = {'sample_id': canonical_sample_id(1), 'split': 'test', 'sequence': 'seq', 'group_id': 'PointOdyssey/v1.2/seq', 'start': 0,
            'end_exclusive': 81, 'run_index': 0, 'ordinal': 0, 'selected_publisher_ids': list(range(8)), 'query_positions': [[10 + i, 20] for i in range(8)],
            'visible_counts': [81] * 8, 'eligible_tracks': 70, 'reappearing_eligible_tracks': 0}
        metadata = metadata_for(source, candidate, '1' * 40, b'unit-test-reference')
        validate_metadata(metadata, expected_commit='1' * 40)
        self.assertEqual(metadata['source']['uri'], 's3://__OMNI_TV2V_BUCKET__/raw/test/binding.json')
        self.assertNotIn('native_width', metadata['optional'])
        fingerprint = metadata['identity']['sample_fingerprint']
        changed = copy.deepcopy(metadata); changed['pipeline']['commit'] = '2' * 40
        self.assertEqual(compute_sample_fingerprint(changed), fingerprint)
        changed['source']['sample_id'] += '-different'
        self.assertNotEqual(compute_sample_fingerprint(changed), fingerprint)
        reordered = copy.deepcopy(metadata)
        reordered['optional'] = dict(reversed(list(reordered['optional'].items())))
        self.assertEqual(compute_sample_fingerprint(reordered), fingerprint)
        changed = copy.deepcopy(metadata); changed['reference']['assets'][0]['sha256'] = 'f' * 64
        self.assertNotEqual(compute_sample_fingerprint(changed), fingerprint)
        changed = copy.deepcopy(metadata); changed['optional']['native_frame_start'] = 1
        self.assertNotEqual(compute_sample_fingerprint(changed), fingerprint)

    def test_unannotated_clip_is_outside_scope_not_an_automatic_selection(self):
        from pipeline.query_quality import curate_queries
        d = self.data()
        result = curate_queries(d['trajs_2d'], d['visibs'], (100, 100),
                                candidate={'split': 'test', 'sequence': 'synthetic', 'start': 0})
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'outside_manual_subject_scope')

    def test_manual_region_never_promotes_stationary_world_points(self):
        from pipeline.query_quality import curate_queries
        xy = np.zeros((81, 30, 2))
        xy[:] = [330, 110]
        xy[:, :, 0] += np.arange(81)[:, None]
        world = np.zeros((81, 30, 3)); world[..., 2] = 10
        result = curate_queries(xy, np.ones((81, 30), bool), (640, 360),
            candidate={'split': 'val', 'sequence': 'r1_new_f', 'start': 972},
            world_xyz=world, first_intrinsics=np.eye(3), first_extrinsics=np.eye(4))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['eligible_tracks'], 0)

    def test_reference_palette_binds_query_rank(self):
        from pipeline.config import QUERY_COLORS
        image = Image.new('RGB', (100, 60), 'black')
        xy = np.array([[[20., 20.], [70., 20.]]])
        mask = np.ones((1, 2), bool)
        result = draw_tracks(image, xy, mask, [923, 17], 0)
        self.assertEqual(result.getpixel((20, 20)), QUERY_COLORS[0])
        self.assertEqual(result.getpixel((70, 20)), QUERY_COLORS[1])
        self.assertEqual(result.tobytes(), draw_tracks(image, xy, mask, [4, 88], 0).tobytes())

    def test_reference_has_only_points_and_no_text_outside_their_disks(self):
        from pipeline.config import QUERY_COLORS
        image = Image.new('RGB', (100, 60), 'black')
        xy = np.array([[[50., 20.], [40., 25.]]])
        result = draw_tracks(image, xy, np.ones((1, 2), bool), [1, 2], 0)
        self.assertEqual(result.getpixel((50, 20)), QUERY_COLORS[0])
        self.assertEqual(result.getpixel((40, 25)), QUERY_COLORS[1])
        pixels = np.asarray(result)
        yy, xx = np.indices(pixels.shape[:2])
        from pipeline.config import POINT_RADIUS
        allowed = np.zeros(pixels.shape[:2], bool)
        for x, y in xy[0]:
            allowed |= (abs(xx - x) <= POINT_RADIUS) & (abs(yy - y) <= POINT_RADIUS)
        self.assertFalse(pixels[~allowed].any())

    def test_raw_cache_identity_is_independent_of_query_curation(self):
        from pipeline.source import Source
        from pipeline.util import identity
        with tempfile.TemporaryDirectory() as temporary:
            source = Source.__new__(Source)
            source.cache = Path(temporary)
            source.raw_inventory_digest = 'a' * 64
            source.inventory_digest = 'b' * 64
            folder = source.cache / 'sequences/test/seq'
            folder.mkdir(parents=True)
            (folder / 'rgb.jpg').write_bytes(b'original')
            members = [{'member': 'rgb.jpg', 'kind': 'rgb', 'size': 8,
                        'sha256': hashlib.sha256(b'original').hexdigest()}]
            source.members = {'test': [{**members[0], 'sequence': 'seq'}]}
            expected = source.sequence_members('test', 'seq')
            receipt = {'members_digest': identity(expected), 'source_inventory_digest': source.raw_inventory_digest}
            (folder / 'complete.json').write_text(json.dumps(receipt))
            self.assertEqual(source.cached_sequence('test', 'seq'), folder)
            receipt['source_inventory_digest'] = source.inventory_digest
            (folder / 'complete.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'cache binding mismatch'):
                source.cached_sequence('test', 'seq')

    def test_archive_paths(self):
        with self.assertRaises(ValueError):
            member_kind('../seq/anno.npz')
        self.assertEqual(member_kind('train/seq/rgbs/rgb_00001.jpg'), ('seq', 'rgb'))
        self.assertIsNone(member_kind('train/seq/depths/depth_00001.png'))


class PublicationTests(unittest.TestCase):
    def test_publication_binds_quality_scope_and_rejects_raw_only_identity(self):
        from pipeline.publish import validate_generation_source
        from pipeline.util import identity
        frozen = json.loads((ROOT / 'source_bindings.json').read_text())
        scope = json.loads((ROOT / 'query_quality_scope.json').read_text())
        from pipeline.query_variants import canonical_variant_id
        variants = json.loads((ROOT / 'query_variant_scope.json').read_text())
        accepted_row = next(row for row in variants['windows'] if row['decision']['accepted'])
        accepted = canonical_variant_id(accepted_row['sample_id'], 1)
        rejected = next(row['sample_id'] for row in scope['windows'] if not row['accepted'])
        generation = {'passed': True, 'producing_commit': 'a' * 40,
                      'source_inventory_digest': identity({'raw': frozen, 'query_quality_scope': scope['scope_digest'], 'query_variant_scope': variants['scope_digest']}),
                      'selected_sample_ids': [accepted]}
        self.assertEqual(validate_generation_source(generation, 'a' * 40), frozen)
        with self.assertRaisesRegex(ValueError, 'frozen source'):
            validate_generation_source({**generation, 'source_inventory_digest': identity(frozen)}, 'a' * 40)
        with self.assertRaisesRegex(ValueError, 'rejected by the quality scope'):
            validate_generation_source({**generation, 'selected_sample_ids': [rejected]}, 'a' * 40)

    def test_multi_object_exclusion_cannot_publish_as_a_new_variant(self):
        from pipeline.publish import validate_generation_source
        from pipeline.query_variants import canonical_variant_id
        from pipeline.util import identity
        frozen = json.loads((ROOT / 'source_bindings.json').read_text())
        scope = json.loads((ROOT / 'query_quality_scope.json').read_text())
        variants = json.loads((ROOT / 'query_variant_scope.json').read_text())
        rejected = next(row for row in variants['windows'] if not row['decision']['accepted'])
        generation = {'passed': True, 'producing_commit': 'a' * 40,
            'source_inventory_digest': identity({'raw': frozen, 'query_quality_scope': scope['scope_digest'], 'query_variant_scope': variants['scope_digest']}),
            'selected_sample_ids': [canonical_variant_id(rejected['sample_id'], 1)]}
        with self.assertRaisesRegex(ValueError, 'rejected by the quality scope'):
            validate_generation_source(generation, 'a' * 40)

    def test_create_resume_corruption_and_provenance_collision(self):
        from botocore.exceptions import ClientError
        from pipeline.publish import publish_file
        class FakeS3:
            def __init__(self):
                self.objects = {}
                self.put_calls = 0
            def head_object(self, Bucket, Key):
                if Key not in self.objects:
                    raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')
                body, metadata = self.objects[Key]
                return {'ContentLength': len(body), 'Metadata': metadata, 'VersionId': 'version-1'}
            def put_object(self, **kwargs):
                self.put_calls += 1
                self.condition = kwargs['IfNoneMatch']
                if kwargs['Key'] in self.objects:
                    raise AssertionError('must not overwrite')
                self.objects[kwargs['Key']] = (kwargs['Body'], kwargs['Metadata'])
                return {'VersionId': 'version-1'}
            def get_object(self, Bucket, Key, VersionId):
                assert VersionId == 'version-1'
                body = self.objects[Key][0]
                return {'Body': io.BytesIO(body), 'ContentLength': len(body), 'VersionId': VersionId}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'prompt.txt'; path.write_bytes(b'sample prompt')
            expected = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            client = FakeS3(); metadata = {'task-id': 'Task_492', 'sha256': expected['sha256']}
            first = publish_file(client, path, 'key', expected, metadata)
            second = publish_file(client, path, 'key', expected, metadata)
            self.assertEqual((first['action'], second['action'], client.put_calls, client.condition), ('created', 'reused_verified', 1, '*'))
            client.objects['key'] = (b'broken prompt', metadata)
            with self.assertRaisesRegex(ValueError, 'body hash'):
                publish_file(client, path, 'key', expected, metadata)
            self.assertEqual(client.put_calls, 1)
            client.objects['key'] = (path.read_bytes(), {'foreign': 'provenance'})
            with self.assertRaisesRegex(ValueError, 'collision'):
                publish_file(client, path, 'key', expected, metadata)
            self.assertEqual(client.put_calls, 1)

    def test_null_version_is_rejected(self):
        from pipeline.publish import readback
        with self.assertRaisesRegex(ValueError, 'non-null'):
            readback(None, 'key', 'null', {'bytes': 1, 'sha256': 'a' * 64})


if __name__ == '__main__':
    unittest.main(verbosity=2)
