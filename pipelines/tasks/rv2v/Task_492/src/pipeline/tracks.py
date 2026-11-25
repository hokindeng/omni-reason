"""Publisher 2D rendering with offline 3D motion and manual subject curation."""
import contextlib
import shutil
import zipfile
from pathlib import Path
import numpy as np
from .config import FRAME_COUNT, STRIDE, LEGACY_TRACK_COUNT, TRACK_COUNT, MIN_VISIBLE_FRAMES, WIDTH, HEIGHT, TASK_ID, TASK_NAME


def contiguous_runs(ids):
    ids = sorted(ids)
    if not ids:
        return []
    result = []
    lo = previous = ids[0]
    for value in ids[1:]:
        if value != previous + 1:
            result.append([lo, previous + 1])
            lo = value
        previous = value
    return result + [[lo, previous + 1]]


@contextlib.contextmanager
def annotation_arrays(annotation, scratch, include_motion=False):
    """Extract named numeric NPYs only, mmap large arrays, delete own scratch."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=False)
    loaded = {}
    try:
        with zipfile.ZipFile(annotation) as archive:
            keys = archive.namelist()
            if len(keys) != len(set(keys)):
                raise ValueError('duplicate NPZ member')
            names = ['trajs_2d.npy']
            if include_motion:
                names += ['trajs_3d.npy', 'intrinsics.npy', 'extrinsics.npy']
            if {'visibs.npy', 'valids.npy'} <= set(keys):
                names += ['visibs.npy', 'valids.npy']
            elif 'visibilities.npy' in keys:
                names += ['visibilities.npy']
            else:
                raise ValueError('unrecognized visibility schema')
            if 'visibilities.npy' in keys and 'visibilities.npy' not in names:
                names.append('visibilities.npy')
            if sum(archive.getinfo(n).file_size for n in names) > shutil.disk_usage(scratch).free - (2 << 30):
                raise ValueError('insufficient annotation scratch reserve')
            for name in names:
                with archive.open(name) as src, (scratch / name).open('xb') as dest:
                    shutil.copyfileobj(src, dest, 1 << 20)
                loaded[name[:-4]] = np.load(scratch / name, mmap_mode='r', allow_pickle=False)
        xy = loaded['trajs_2d']
        if xy.ndim != 3 or xy.shape[-1] != 2 or xy.dtype.kind not in 'fi':
            raise ValueError('invalid publisher 2D trajectory array')
        if any(v.shape != xy.shape[:2] for k, v in loaded.items() if k in ('visibs', 'valids', 'visibilities')):
            raise ValueError('visibility/trajectory shape mismatch')
        if include_motion and (loaded['trajs_3d'].shape != xy.shape[:2] + (3,)
                or loaded['intrinsics'].shape != (len(xy), 3, 3)
                or loaded['extrinsics'].shape != (len(xy), 4, 4)):
            raise ValueError('motion annotation shape mismatch')
        yield loaded
    finally:
        for value in loaded.values():
            if getattr(value, '_mmap', None) is not None:
                value._mmap.close()
        shutil.rmtree(scratch)


def visible_window(data, start, width, height):
    stop = start + FRAME_COUNT
    xy = data['trajs_2d'][start:stop]
    if len(xy) != FRAME_COUNT:
        raise ValueError('short annotation window')
    if 'visibs' in data:
        visible, valid = data['visibs'][start:stop], data['valids'][start:stop]
        if not np.isfinite(visible).all() or not np.isfinite(valid).all():
            raise ValueError('nonfinite visibility flags')
        if not np.isin(visible, (0, 1)).all() or not np.isin(valid, (0, 1)).all():
            raise ValueError('unknown v1.2 visibility flag')
        visible, valid = visible > 0, valid > 0
        if 'visibilities' in data:
            legacy = data['visibilities'][start:stop]
            if not np.array_equal(visible, legacy == 1) or not np.array_equal(valid, legacy < 2):
                raise ValueError('conflicting publisher visibility schemas')
    else:
        flags = data['visibilities'][start:stop]
        if not np.isfinite(flags).all():
            raise ValueError('nonfinite visibility flags')
        if not np.isin(flags, (0, 1, 2)).all():
            raise ValueError('unknown legacy visibility flag')
        visible, valid = flags == 1, flags < 2
    finite = np.isfinite(xy).all(axis=2)
    inside = finite & (xy[..., 0] >= 0) & (xy[..., 0] < width) & (xy[..., 1] >= 0) & (xy[..., 1] < height)
    return xy, visible & valid & inside


def select_legacy_tracks(xy, mask):
    eligible = np.flatnonzero(mask[0] & (mask.sum(axis=0) >= MIN_VISIBLE_FRAMES))
    if len(eligible) < LEGACY_TRACK_COUNT:
        return [], len(eligible), 0
    reappearing = ((~mask[:-1]) & mask[1:]).any(axis=0)[eligible]
    positions = xy[0, eligible].astype(np.float64)
    selected, picked = [], np.zeros(len(eligible), dtype=bool)
    nearest = np.full(len(eligible), np.inf)
    for stratum in [reappearing, ~reappearing]:
        for _ in range(min(LEGACY_TRACK_COUNT - len(selected), int(stratum.sum()))):
            choices = np.flatnonzero(stratum & ~picked)
            k = int(choices[np.argmax(nearest[choices])])
            selected.append(int(eligible[k]))
            picked[k] = True
            difference = positions - positions[k]
            nearest = np.minimum(nearest, np.einsum('ij,ij->i', difference, difference))
    return selected, len(eligible), int(reappearing.sum())


def enumerate_windows(data, rgb_ids, width, height, split, sequence):
    frame_count = len(data['trajs_2d'])
    ids = sorted(rgb_ids)
    if ids != list(range(frame_count)):
        raise ValueError('publisher RGB/annotation frame bijection failed')
    for run_index, (lo, hi) in enumerate(contiguous_runs(ids)):
        for ordinal, start in enumerate(range(lo, hi - FRAME_COUNT + 1, STRIDE)):
            xy, mask = visible_window(data, start, width, height)
            selected, eligible, reappearing = select_legacy_tracks(xy, mask)
            reason = 'accepted' if len(selected) == LEGACY_TRACK_COUNT else 'fewer_than_64_eligible_tracks'
            if selected and not mask[:, selected].any(axis=1).all():
                reason = 'empty_target_frame_after_selection'
            yield {'split': split, 'sequence': sequence, 'run_index': run_index,
                   'ordinal': ordinal, 'start': start, 'end_exclusive': start + FRAME_COUNT,
                   'eligible_tracks': eligible, 'reappearing_eligible_tracks': reappearing,
                   'selected_publisher_ids': selected, 'reason': reason,
                   'visible_counts': mask[:, selected].sum(axis=0).tolist() if selected else []}


def query_candidate(data, candidate, size):
    from .query_quality import curate_queries
    xy, mask = visible_window(data, candidate['start'], *size)
    start = candidate['start']
    quality = curate_queries(xy, mask, size, candidate=candidate,
                            world_xyz=data['trajs_3d'][start:start + FRAME_COUNT],
                            first_intrinsics=data['intrinsics'][start],
                            first_extrinsics=data['extrinsics'][start])
    if 'query_variant_index' in candidate:
        from .query_variants import curate_variants, VARIANT_CONTRACT
        decision = curate_variants(xy, mask, size, candidate=candidate,
            world_xyz=data['trajs_3d'][start:start + FRAME_COUNT],
            first_intrinsics=data['intrinsics'][start], first_extrinsics=data['extrinsics'][start],
            max_sets=candidate['variant_maximum_sets'])
        if decision != candidate['variant_decision']:
            raise ValueError('frozen variant decision does not reproduce')
        variant = decision['variants'][candidate['query_variant_index'] - 1]
        quality = {'eligible_tracks': quality['eligible_tracks'], **variant, 'accepted': True,
                   'reason': 'accepted', 'manual_region_annotation_sha256': decision['manual_region_annotation_sha256'],
                   'pair_checks': decision['pair_checks'], 'variant_contract': VARIANT_CONTRACT}
    if not quality['accepted']:
        raise ValueError('query quality gate failed: ' + quality['reason'])
    ids = quality['selected_publisher_ids']
    if 'query_variant_index' not in candidate and 'quality_selection' in candidate and quality != candidate['quality_selection']:
        raise ValueError('frozen quality-census selection does not reproduce')
    positions = xy[0, ids].astype(np.float64) * np.array([WIDTH / size[0], HEIGHT / size[1]])
    return {**candidate, 'selected_publisher_ids': ids,
            'query_positions': positions.tolist(), 'query_quality': quality,
            'eligible_tracks': quality['eligible_tracks'],
            'visible_counts': mask[:, ids].sum(axis=0).tolist(),
            'reappearing_eligible_tracks': int(((~mask[:-1, ids]) & mask[1:, ids]).any(axis=0).sum())}


def canonical_sample_id(ordinal):
    return f'{TASK_ID}_{TASK_NAME}_{int(ordinal):09d}'
