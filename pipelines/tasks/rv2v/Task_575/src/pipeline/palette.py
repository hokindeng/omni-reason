"""Unique colors from category and observable first-appearance order."""
import hashlib
import json
from pathlib import Path

import numpy as np

CATEGORIES = json.loads((Path(__file__).with_name('categories.json')).read_text())
CATEGORY_BY_NATIVE_ID = {item['id'] + 1: item for item in CATEGORIES}
PALETTE_VERSION = 'voc-category-canonical-first-appearance-v2'
ORDER_RULE = 'within-category: first-frame-index, leftmost-x, topmost-y-at-leftmost-x; zero-based'
CATEGORY_TABLE_SHA256 = hashlib.sha256(Path(__file__).with_name('categories.json').read_bytes()).hexdigest()


def voc_color(code):
    red = green = blue = 0
    for bit in range(8):
        red |= ((code >> 0) & 1) << (7 - bit)
        green |= ((code >> 1) & 1) << (7 - bit)
        blue |= ((code >> 2) & 1) << (7 - bit)
        code >>= 3
    return red, green, blue


def decode_label(label):
    if label == 0:
        return 0, None
    if 1 <= label <= 124:
        category, instance = label, None
    elif 125 <= label <= 12499:
        category, instance = divmod(label, 100)
    else:
        raise ValueError('Native panoptic label out of range')
    item = CATEGORY_BY_NATIVE_ID.get(category)
    if item is None or bool(item['isthing']) != (instance is not None):
        raise ValueError('Native category type/instance encoding mismatch: ' + str(label))
    return category, instance


def canonical_color(category, rank=None):
    if category == 0 and rank is None:
        return 0, 0, 0
    item = CATEGORY_BY_NATIVE_ID.get(category)
    if item is None or bool(item['isthing']) != (rank is not None):
        raise ValueError('Category/canonical instance type mismatch')
    if rank is not None and (not isinstance(rank, int) or not 0 <= rank < 100):
        raise ValueError('Canonical instance rank must be an integer in 0..99')
    return voc_color(category if rank is None else category + 128 * (rank + 1))


class CanonicalPalette:
    """Original IDs join a track across frames but never break ordering ties."""

    def __init__(self):
        self.first = {}
        self.frame_count = 0

    def observe(self, mask, frame_id):
        if mask.ndim != 2 or mask.dtype != np.uint16 or not mask.size:
            raise ValueError('Expected nonempty native uint16 panomask')
        # Transposed C flattening visits columns left-to-right, then rows top-to-bottom.
        labels, first_positions = np.unique(mask.T, return_index=True)
        height = mask.shape[0]
        for value, position in zip(labels, first_positions):
            label = int(value)
            decode_label(label)
            if label not in self.first:
                self.first[label] = {'frame_index': self.frame_count, 'frame_id': str(frame_id),
                                     'x': int(position) // height, 'y': int(position) % height}
        self.frame_count += 1

    def specification(self):
        groups = {}
        for label, first in self.first.items():
            category, instance = decode_label(label)
            if instance is not None:
                groups.setdefault(category, []).append((first['frame_index'], first['x'], first['y'], label))
        ranks = {}
        for rows in groups.values():
            if len({row[:3] for row in rows}) != len(rows):
                raise ValueError('Impossible first-appearance tie between disjoint instances')
            for rank, row in enumerate(sorted(rows, key=lambda row: row[:3])):
                ranks[row[3]] = rank
        labels = []
        for label in sorted(self.first):
            category, instance = decode_label(label)
            rank = ranks.get(label)
            item = CATEGORY_BY_NATIVE_ID.get(category)
            labels.append({'native_label_id': label, 'category_id': category,
                           'category_name': item['name'] if item else 'VOID',
                           'kind': ('thing' if instance is not None else 'stuff') if item else 'void',
                           'source_instance_index': instance, 'canonical_instance_index': rank,
                           'first_appearance': self.first[label], 'rgb': list(canonical_color(category, rank))})
        return {'version': PALETTE_VERSION, 'category_table_sha256': CATEGORY_TABLE_SHA256,
                'instance_order': ORDER_RULE, 'void_rgb': [0, 0, 0],
                'color_code': 'stuff: category_id; thing: category_id + 128 * (canonical_instance_index + 1)',
                'rgb_rule': 'Pascal/VOC bit interleaving, eight rounds, most-significant output bits first',
                'labels': labels}


def colorize(mask, specification):
    if mask.ndim != 2 or mask.dtype != np.uint16:
        raise ValueError('Expected native two-dimensional uint16 panomask')
    colors = {r['native_label_id']: r['rgb'] for r in specification['labels']}
    labels = np.unique(mask)
    lookup = np.zeros((65536, 3), dtype=np.uint8)
    for label in labels:
        if int(label) not in colors:
            raise ValueError('Native label absent from this sequence canonical palette')
        lookup[int(label)] = colors[int(label)]
    return lookup[mask]


def build_prompt():
    return (
        'Using the object and background color assignments in the supplied JSON reference, '
        'produce a panoptic segmentation video. Use the reference frame locations to identify '
        'each object, and keep its assigned color whenever it is visible, including after '
        'occlusion or reappearance. Keep unannotated regions black, and preserve the original '
        'framing and timing.\n'
    )


def stable_interior(mask):
    """Exclude a two-pixel region around every label/image boundary."""
    interior = np.zeros(mask.shape, dtype=bool)
    if min(mask.shape) < 5:
        return interior
    center = mask[2:-2, 2:-2]
    valid = np.ones(center.shape, dtype=bool)
    height, width = mask.shape
    for dy in range(5):
        for dx in range(5):
            valid &= center == mask[dy:height - 4 + dy, dx:width - 4 + dx]
    interior[2:-2, 2:-2] = valid
    return interior
