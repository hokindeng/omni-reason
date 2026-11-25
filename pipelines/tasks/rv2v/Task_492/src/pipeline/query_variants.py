"""Deterministic, visually distinct query sets within verified moving subjects.

All distances are measured after normalization to 640 x 360. A new publisher
ID alone is never sufficient: every cross-set point must pass spatial and
co-visible trajectory separation. No synthetic or interpolated labels.
"""
import warnings
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .query_quality import curate_queries, region_spec, QUALITY_CONTRACT
from .camera_motion import fixed_camera_motion

VARIANT_CONTRACT = {
    'version': 'multi-object-query-sets-v2', 'default_sets': 2, 'maximum_sets': 2,
    'multi_object_algorithm_sha256': hashlib.sha256(Path(__file__).with_name('object_diversity.py').read_bytes()).hexdigest(),
    'minimum_objects_per_set': 2, 'maximum_points_per_object': 8,
    'query_count': 16, 'coordinate_space': [640, 360],
    'same_publisher_ids_between_sets': 0,
    'minimum_cross_set_initial_distance_pixels': 24,
    'trajectory_far_distance_pixels': 20,
    'minimum_far_fraction_of_each_points_visible_frames': .70,
    'within_set_initial_separation_pixels': 8,
    'minimum_visible_queries_per_frame': 8,
    'pair_preference': 'each set spans multiple annotated moving subjects; a second set uses different object composition and must pass all separation checks',
    'fallback': 'keep one complete multi-object set; exclude single-subject windows; never split body parts',
    'split_grouping': 'all variants retain original source_group_id and official split',
    'scope': 'verified manual moving-subject regions only; outside scope is not a quality failure',
    'overlapping_subject_regions': 'exclude multiply assigned points from alternative sets',
    'whole_subject_coverage': 'multi-start farthest-point spread across 2 to 4 objects, with visibility coverage tie-breaks',
}


def separation_metrics(xy, mask, left, right):
    """Symmetric all-frame nearest-neighbour check, including near-ID substitutes."""
    left, right = list(left), list(right)
    if not left or not right or set(left) & set(right):
        return {'passed': False, 'reason': 'empty_or_shared_ids'}
    distances = np.linalg.norm(xy[:, left, None] - xy[:, None, right], axis=-1)
    joint = mask[:, left, None] & mask[:, None, right]
    distances = np.where(joint, distances, np.inf)
    first = float(distances[0].min())
    fractions = []
    for nearest, valid in ((distances.min(2), mask[:, left]),
                           (distances.min(1), mask[:, right])):
        # Frames with no other-set visible points cannot provide separation evidence.
        far = (nearest >= VARIANT_CONTRACT['trajectory_far_distance_pixels']) & np.isfinite(nearest) & valid
        fractions.extend((far.sum(0) / np.maximum(valid.sum(0), 1)).tolist())
    minimum = float(min(fractions))
    return {'passed': first >= VARIANT_CONTRACT['minimum_cross_set_initial_distance_pixels']
            and minimum >= VARIANT_CONTRACT['minimum_far_fraction_of_each_points_visible_frames'],
            'shared_ids': 0, 'minimum_initial_distance_pixels': first,
            'minimum_per_point_far_fraction': minimum}


def separated_pool(xy, mask, pool, previous):
    """Necessary per-candidate checks; complete set is subsequently checked symmetrically."""
    previous = sorted({i for group in previous for i in group})
    if not previous:
        return np.asarray(pool, dtype=int)
    retained = []
    for block in np.array_split(np.asarray(pool, dtype=int), max(1, (len(pool) + 255) // 256)):
        if not len(block):
            continue
        distances = np.linalg.norm(xy[:, block, None] - xy[:, None, previous], axis=-1)
        joint = mask[:, block, None] & mask[:, None, previous]
        nearest = np.where(joint, distances, np.inf).min(2)
        far = (nearest >= VARIANT_CONTRACT['trajectory_far_distance_pixels']) & np.isfinite(nearest) & mask[:, block]
        fraction = far.sum(0) / np.maximum(mask[:, block].sum(0), 1)
        valid = (~np.isin(block, previous)
                 & (nearest[0] >= VARIANT_CONTRACT['minimum_cross_set_initial_distance_pixels'])
                 & (fraction >= VARIANT_CONTRACT['minimum_far_fraction_of_each_points_visible_frames']))
        retained.extend(block[valid].tolist())
    return np.asarray(retained, dtype=int)


def select_set(xy, mask, pool):
    """Space points over the specified subject/part, using visibility as a tie-breaker."""
    pool = np.asarray(sorted(set(map(int, pool))), dtype=int)
    picked = []
    nearest = np.full(len(pool), np.inf)
    if len(pool) < 16:
        return []
    center = np.median(xy[0, pool], axis=0)
    lo, hi = xy[0, pool, 1].min(), xy[0, pool, 1].max()
    bands = np.clip(((xy[0, pool, 1] - lo) / max(hi - lo, 1e-9) * 3).astype(int), 0, 2)
    for step in range(16):
        choices = np.flatnonzero((nearest >= 8) & ((bands == step) if step < 3 else True))
        if not len(choices):
            return []
        coverage = mask[:, picked].sum(1) if picked else np.zeros(81)
        gain = (mask[:, pool[choices]] / (1 + coverage[:, None]) ** 2).mean(0)
        gain /= gain.max() + 1e-9
        if step:
            spread = np.minimum(nearest[choices] / 50, 1)
        else:
            spread = np.linalg.norm(xy[0, pool[choices]] - center, axis=1)
            spread /= spread.max() + 1e-9
        idx = int(choices[np.argmax(.65 * spread + .35 * gain)])
        picked.append(int(pool[idx]))
        nearest = np.minimum(nearest, np.linalg.norm(xy[0, pool] - xy[0, pool[idx]], axis=1))
    return picked if int(mask[:, picked].sum(1).min()) >= 8 else []


def subject_pools(xy, mask, size, candidate, world_xyz, first_intrinsics, first_extrinsics):
    """Same point-quality limits as the reviewed baseline, within annotated subjects."""
    spec = region_spec(candidate)
    if spec is None:
        return []
    cfg = QUALITY_CONTRACT
    three = fixed_camera_motion(world_xyz, first_intrinsics, first_extrinsics, native_size=size)
    gap = np.zeros(mask.shape[1], dtype=int)
    longest = gap.copy()
    for visible in mask:
        gap = np.where(visible, 0, gap + 1)
        longest = np.maximum(longest, gap)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        motion = np.nanpercentile(np.where(mask, np.linalg.norm(xy - xy[:1], axis=2), np.nan), 90, axis=0)
    max_step = np.where(mask[:-1] & mask[1:], steps, 0).max(0)
    quality = (mask[:cfg['initial_visible_frames']].all(0)
               & (mask.mean(0) >= cfg['minimum_visible_fraction'])
               & (longest <= cfg['maximum_hidden_run_frames'])
               & (max_step <= cfg['maximum_adjacent_visible_step_pixels'])
               & (motion >= cfg['minimum_motion_p90_pixels']) & three['accepted'])
    p0 = np.nan_to_num(xy[0], nan=-1, posinf=-1, neginf=-1).astype(int)
    memberships = []
    for group in spec['groups']:
        region = Image.new('1', (640, 360))
        draw = ImageDraw.Draw(region)
        for poly in group['polygons']:
            draw.polygon([tuple(p) for p in poly], fill=1)
        inside = np.array(region)[p0[:, 1].clip(0, 359), p0[:, 0].clip(0, 639)] & mask[0]
        memberships.append((group['name'], inside))
    assignment_count = np.stack([inside for _, inside in memberships]).sum(0)
    return [(name, np.flatnonzero(quality & inside & (assignment_count == 1)))
            for name, inside in memberships]


def curate_variants(native_xy, mask, size, *, candidate, world_xyz,
                    first_intrinsics, first_extrinsics, max_sets=2):
    if max_sets not in (1, 2):
        raise ValueError('max_sets must be 1 or 2')
    baseline = curate_queries(native_xy, mask, size, candidate=candidate, world_xyz=world_xyz,
        first_intrinsics=first_intrinsics, first_extrinsics=first_extrinsics)
    if not baseline['accepted']:
        return {'accepted': False, 'reason': baseline['reason'], 'variants': [], 'pair_checks': []}
    from .object_diversity import curate
    decision = curate(native_xy, mask, size, candidate=candidate, world_xyz=world_xyz,
        first_intrinsics=first_intrinsics, first_extrinsics=first_extrinsics)
    if max_sets == 1:
        decision['variants'] = decision['variants'][:1]
        decision['pair_checks'] = []
        if decision['accepted']:
            decision['reason'] = 'one_balanced_multi_object_set'
    decision.update(requested_sets=max_sets, variant_count=len(decision['variants']),
        manual_region_annotation_sha256=baseline['manual_region_annotation_sha256'])
    decision.setdefault('pair_checks', [])
    for pair in decision['pair_checks']:
        pair.update(left_variant=1, right_variant=2)
    return decision


def canonical_variant_id(base_sample_id, variant_index):
    """Reserve a separate numeric range; a changed query never reuses an old ID."""
    if variant_index not in (1, 2, 3):
        raise ValueError('query variant index out of range')
    prefix, ordinal = base_sample_id.rsplit('_', 1)
    ordinal = int(ordinal)
    if not 1 <= ordinal < 100000:
        raise ValueError('source ordinal outside reserved variant mapping')
    return prefix + '_' + str(200000 + 3 * (ordinal - 1) + variant_index).zfill(9)


def load_variant_scope(base_scope, base_digest, path):
    """Validate every source binding before a variant can enter generation."""
    import json
    from pathlib import Path
    from .util import identity, sha256
    scope = json.loads(Path(path).read_text())
    digest = scope.pop('scope_digest')
    expected = [r for r in base_scope['windows'] if r['accepted']]
    if (identity(scope) != digest or scope['base_query_scope_digest'] != base_digest
            or scope['contract'] != VARIANT_CONTRACT
            or scope['algorithm_sha256'] != sha256(Path(__file__))
            or len(scope['windows']) != len(expected)):
        raise ValueError('variant scope identity mismatch')
    all_ids = []
    for row, baseline in zip(scope['windows'], expected):
        if any(row[k] != baseline[k] for k in ('sample_id', 'split', 'sequence', 'start')):
            raise ValueError('variant base window order or identity mismatch')
        d = row['decision']
        if (d['accepted'] != (d['variant_count'] > 0) or not 0 <= d['variant_count'] <= scope['maximum_sets']
                or len(d['variants']) != d['variant_count']
                or len(d['pair_checks']) != d['variant_count'] * (d['variant_count'] - 1) // 2
                or d['manual_region_annotation_sha256'] != baseline['manual_region_annotation_sha256']):
            raise ValueError('incomplete variant decision')
        for i, v in enumerate(d['variants'], start=1):
            ids = v['selected_publisher_ids']
            if (v['variant_index'] != i or len(ids) != 16 or len(set(ids)) != 16
                    or v['minimum_visible_queries'] < 8
                    or min(v['per_point_visible_frames']) < 57
                    or not 2 <= len(v['object_names']) <= 4
                    or set(v['object_names']) != set(v['object_counts'])
                    or sum(v['object_counts'].values()) != 16
                    or max(v['object_counts'].values()) > 8):
                raise ValueError('invalid variant selection')
            all_ids.append(canonical_variant_id(row['sample_id'], i))
        expected_pairs = [(i, j) for i in range(1, d['variant_count'] + 1) for j in range(i + 1, d['variant_count'] + 1)]
        if [(p['left_variant'], p['right_variant']) for p in d['pair_checks']] != expected_pairs:
            raise ValueError('variant pair coverage mismatch')
        for pair in d['pair_checks']:
            a = d['variants'][pair['left_variant'] - 1]['selected_publisher_ids']
            b = d['variants'][pair['right_variant'] - 1]['selected_publisher_ids']
            if (not pair['passed'] or pair['shared_ids'] != 0 or set(a) & set(b)
                    or pair['minimum_initial_distance_pixels'] < VARIANT_CONTRACT['minimum_cross_set_initial_distance_pixels']
                    or pair['minimum_per_point_far_fraction'] < VARIANT_CONTRACT['minimum_far_fraction_of_each_points_visible_frames']):
                raise ValueError('variant pair separation failed')
    if len(set(all_ids)) != len(all_ids) or len(all_ids) != scope['sample_count']:
        raise ValueError('variant sample accounting mismatch')
    return scope, digest
