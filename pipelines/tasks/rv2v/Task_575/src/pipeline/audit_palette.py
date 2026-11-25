"""Independent first-appearance oracle and source-ID permutation challenge."""
import numpy as np

from .palette import (CATEGORY_BY_NATIVE_ID, CATEGORY_TABLE_SHA256, ORDER_RULE,
                      PALETTE_VERSION, CanonicalPalette)


def verify_palette(mask_frames, frame_ids, specification):
    if (specification['version'] != PALETTE_VERSION
            or specification['category_table_sha256'] != CATEGORY_TABLE_SHA256
            or specification['instance_order'] != ORDER_RULE
            or specification['void_rgb'] != [0, 0, 0]):
        raise ValueError('Palette convention differs from the task contract')
    claimed = {r['native_label_id']: r for r in specification['labels']}
    if len(claimed) != len(specification['labels']):
        raise ValueError('Duplicate palette label')
    seen = {}
    renamed_tracker = CanonicalPalette()
    rename = np.arange(65536, dtype=np.uint16)
    # Reverse all 100 source-ID slots within every thing category, leaving geometry intact.
    for category, item in CATEGORY_BY_NATIVE_ID.items():
        if item['isthing']:
            for instance in range(100):
                rename[100 * category + instance] = 100 * category + 99 - instance
    frames = 0
    for frame_index, mask in enumerate(mask_frames):
        if frame_index >= len(frame_ids):
            raise ValueError('Extra source frame in palette audit')
        if mask.ndim != 2 or mask.dtype != np.uint16 or not mask.size:
            raise ValueError('Invalid source mask in palette audit')
        for value in np.unique(mask):
            label = int(value)
            if label in seen:
                continue
            if label == 0:
                category, instance, kind, name = 0, None, 'void', 'VOID'
            else:
                category, instance = (label, None) if label <= 124 else divmod(label, 100)
                item = CATEGORY_BY_NATIVE_ID.get(category)
                if item is None or bool(item['isthing']) != (instance is not None):
                    raise ValueError('Invalid native label in independent palette audit')
                kind, name = ('thing' if instance is not None else 'stuff'), item['name']
            # Deliberately independent of the production transposed-unique implementation.
            ys, xs = np.nonzero(mask == label)
            x = int(xs.min())
            y = int(ys[xs == x].min())
            seen[label] = {'native_label_id': label, 'category_id': category, 'category_name': name,
                           'kind': kind, 'source_instance_index': instance,
                           'first_appearance': {'frame_index': frame_index, 'frame_id': str(frame_ids[frame_index]),
                                                'x': x, 'y': y}}
        renamed_tracker.observe(rename[mask], frame_ids[frame_index])
        frames += 1
    if frames != len(frame_ids) or not frames or set(seen) != set(claimed):
        raise ValueError('Source/palette coverage mismatch')
    groups = {}
    for label, row in seen.items():
        if row['kind'] == 'thing':
            groups.setdefault(row['category_id'], []).append(label)
    ranks = {}
    for group in groups.values():
        ordered = sorted(group, key=lambda label: tuple(seen[label]['first_appearance'][k]
                                                        for k in ('frame_index', 'x', 'y')))
        ranks.update({label: rank for rank, label in enumerate(ordered)})
    for label, row in seen.items():
        rank = ranks.get(label)
        code = row['category_id'] + (128 * (rank + 1) if rank is not None else 0)
        rgb = [sum(((code // 2 ** (3 * bit + channel)) % 2) * 2 ** (7 - bit)
                   for bit in range(8)) for channel in range(3)]
        row.update({'canonical_instance_index': rank, 'rgb': rgb})
        if claimed[label] != row:
            raise ValueError('Incorrect canonical order, category, color or first appearance')
    swapped = {r['native_label_id']: r for r in renamed_tracker.specification()['labels']}
    for label, row in seen.items():
        other = swapped[int(rename[label])]
        for field in ('category_id', 'category_name', 'kind', 'canonical_instance_index', 'first_appearance', 'rgb'):
            if row[field] != other[field]:
                raise ValueError('Source-ID permutation changed the canonical Target')
    return {'status': 'PASS', 'frames': frames, 'labels': len(seen), 'thing_instances': len(ranks),
            'independent_order_and_rgb_oracle': 'PASS', 'source_id_permutation_invariance': 'PASS',
            'permutation': 'source thing instance index i -> 99-i, same masks and tracks',
            'equivalence': 'every native pixel maps to identical RGB after source-ID renaming',
            'palette_version': PALETTE_VERSION}
