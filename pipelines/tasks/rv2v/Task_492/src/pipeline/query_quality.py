"""Frozen manual subject scope and reproducible publisher-only query curation."""
import json
import warnings
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .camera_motion import fixed_camera_motion

ROOT = Path(__file__).resolve().parents[2]
QUALITY_CONTRACT = {
    'version': 'manual-subject-motion-coverage-v1', 'query_count': 16,
    'coordinate_space': [640, 360], 'initial_visible_frames': 5,
    'minimum_visible_fraction': .70, 'maximum_hidden_run_frames': 30,
    'maximum_adjacent_visible_step_pixels': 45,
    'minimum_motion_p90_pixels': 12, 'minimum_initial_separation_pixels': 8,
    'minimum_visible_queries_per_frame': 8,
    'motion': 'publisher world tracks projected through first camera; all depths positive and projections finite',
    'subject_scope': 'manual first-frame polygons in subject_regions.json; no whole-dataset semantic claim',
    'coverage': 'reject actors lacking any vertical third; allocate 16 evenly across retained actors',
    'selection': 'required vertical bands, then 0.75 visibility gain + 0.25 spatial spread; publisher-ID ties',
    'future_use': 'offline quality curation only; Reference contains frame-zero positions only',
}


def region_spec(candidate):
    manifest = json.loads((ROOT / 'subject_regions.json').read_text())
    matches = [c for c in manifest['clips'] if all(c[k] == candidate[k] for k in ('split', 'sequence', 'start'))]
    if len(matches) > 1:
        raise ValueError('duplicate manual clip scope')
    return matches[0] if matches else None


def curation_bindings():
    from .util import sha256
    return {p: sha256(ROOT / p) for p in ('subject_regions.json', 'src/pipeline/camera_motion.py')}


def curate_queries(native_xy, mask, size, *, candidate=None, world_xyz=None,
                   first_intrinsics=None, first_extrinsics=None):
    spec = region_spec(candidate) if candidate is not None else None
    if spec is None:
        return {'accepted': False, 'reason': 'outside_manual_subject_scope', 'eligible_tracks': 0}
    xy = np.asarray(native_xy, dtype=np.float64) * [640 / size[0], 360 / size[1]]
    if xy.shape != (*mask.shape, 2) or mask.shape[0] != 81:
        raise ValueError('quality curation requires an aligned 81-frame window')
    if world_xyz is None:
        raise ValueError('manual subject curation requires source 3D motion labels')
    three = fixed_camera_motion(world_xyz, first_intrinsics, first_extrinsics, native_size=size)
    gap = np.zeros(mask.shape[1], dtype=np.int64)
    longest = gap.copy()
    for visible in mask:
        gap = np.where(visible, 0, gap + 1)
        longest = np.maximum(longest, gap)
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=2)
        motion = np.nanpercentile(np.where(mask, np.linalg.norm(xy - xy[:1], axis=2), np.nan), 90, axis=0)
    max_step = np.where(mask[:-1] & mask[1:], steps, 0).max(axis=0)
    quality = (mask[:5].all(0) & (mask.mean(0) >= .70) & (longest <= 30)
               & (max_step <= 45) & (motion >= 12) & three['accepted'])
    p0 = np.nan_to_num(xy[0], nan=-1, posinf=-1, neginf=-1).astype(int)
    active, excluded = [], []
    for group in spec['groups']:
        region = Image.new('1', (640, 360))
        draw = ImageDraw.Draw(region)
        for poly in group['polygons']:
            draw.polygon([tuple(p) for p in poly], fill=1)
        membership = np.array(region)[p0[:, 1].clip(0, 359), p0[:, 0].clip(0, 639)] & mask[0]
        pool = np.flatnonzero(quality & membership)
        coords = np.concatenate([np.array(p) for p in group['polygons']])
        lo, hi = coords[:, 1].min(), coords[:, 1].max()
        bands = np.clip(((xy[0, pool, 1] - lo) / (hi - lo) * 3).astype(int), 0, 2)
        counts = np.bincount(bands, minlength=3)
        if (counts > 0).all():
            active.append((group, pool, bands))
        else:
            excluded.append({'group': group['name'], 'reason': 'missing_vertical_coverage', 'band_candidates': counts.tolist()})
    ids, group_results = [], []
    for rank, (group, pool, bands) in enumerate(active):
        quota = 16 // len(active) + (rank < 16 % len(active))
        required = ([0, 1, 2] + [-1] * (quota - 3)) if len(active) > 1 else [0, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2] + [-1] * 5
        picked = []
        nearest = np.full(len(pool), np.inf)
        used = np.isin(pool, ids)
        for band in required:
            choices = np.flatnonzero(~used & (nearest >= 8) & ((bands == band) if band >= 0 else np.ones(len(pool), bool)))
            if not len(choices):
                break
            coverage = mask[:, ids + picked].sum(1) if ids + picked else np.zeros(81)
            gain = (mask[:, pool[choices]] / (1 + coverage[:, None]) ** 2).mean(0)
            gain /= gain.max() + 1e-9
            spread = np.minimum(nearest[choices] / 40, 1) if picked else np.ones(len(choices))
            idx = int(choices[np.argmax(.75 * gain + .25 * spread)])
            picked.append(int(pool[idx]))
            used[idx] = True
            nearest = np.minimum(nearest, np.linalg.norm(xy[0, pool] - xy[0, pool[idx]], axis=1))
        ids += picked
        group_results.append({'group': group['name'], 'eligible': len(pool),
                              'band_candidates': np.bincount(bands, minlength=3).tolist(),
                              'selected': picked,
                              'selected_band_counts': np.bincount([int(bands[np.flatnonzero(pool == i)[0]]) for i in picked], minlength=3).tolist()})
    minimum = int(mask[:, ids].sum(1).min()) if ids else 0
    accepted = len(ids) == 16 and len(set(ids)) == 16 and minimum >= 8
    return {'eligible_tracks': int(quality.sum()), 'accepted': accepted,
            'reason': 'accepted' if accepted else 'insufficient_subject_coverage_or_visibility',
            'selected_publisher_ids': ids, 'groups': group_results, 'excluded_groups': excluded,
            'minimum_visible_queries': minimum,
            'selected_visible_fraction': float(mask[:, ids].mean()) if ids else 0.,
            'maximum_selected_step_pixels': float(max_step[ids].max()) if ids else 0.,
            'maximum_selected_hidden_run_frames': int(longest[ids].max()) if ids else 0,
            'minimum_selected_fixed_camera_motion_p90_pixels': float(three['motion_p90_pixels'][ids].min()) if ids else 0.,
            'manual_region_annotation_sha256': spec['annotation_sha256']}
