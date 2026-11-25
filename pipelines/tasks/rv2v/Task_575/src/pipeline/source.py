"""Pinned archive inventory; no network, source rewrites or label invention."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

from .config import INVENTORY_SHA256, RAW_BYTES, RAW_SHA256, RAW_URI, RAW_VERSION


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_new_json(path, value):
    path = Path(path)
    data = json.dumps(value, indent=2, ensure_ascii=False).encode() + b'\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Existing JSON differs; refusing overwrite: ' + str(path))
        return
    with path.open('xb') as stream:
        stream.write(data)


def source_group(source_id):
    if not re.fullmatch(r'[0-9]+_[A-Za-z0-9_-]{11}', source_id):
        raise ValueError('Unrecognized upstream source ID: ' + source_id)
    return source_id.split('_', 1)[1]


def select_candidates(split_lists, frame_stems):
    """Pure source policy shared by the census and temporary adversarial checks."""
    seen = set()
    groups = collections.defaultdict(set)
    for split in ('train', 'val', 'test'):
        rows = split_lists[split]
        if len(rows) != len(set(rows)) or seen.intersection(rows):
            raise ValueError('Repeated source ID within or across splits')
        seen.update(rows)
        for source_id in rows:
            groups[source_group(source_id)].add(split)
    cross = {group for group, splits in groups.items() if len(splits) > 1}
    candidates, excluded = [], []
    for split in ('train', 'val', 'test'):
        for source_id in sorted(split_lists[split]):
            rgb, mask = frame_stems[source_id]
            reasons = []
            if not rgb:
                raise ValueError('Missing RGB: ' + source_id)
            if not mask:
                reasons.append('no_public_masks')
            elif rgb != mask:
                raise ValueError('Exact RGB/mask stem mismatch: ' + source_id)
            if source_group(source_id) in cross:
                reasons.append('upstream_source_group_crosses_official_splits')
            if any(int(b) - int(a) != 3 for a, b in zip(rgb, rgb[1:])):
                reasons.append('nonuniform_native_annotation_cadence')
            row = {'split': split, 'source_id': source_id}
            if reasons:
                excluded.append(dict(row, reasons=reasons))
            else:
                if split == 'test':
                    raise ValueError('Unexpected public test annotations for fixed release')
                candidates.append(dict(row, frame_stems=rgb))
    return candidates, excluded, sorted(cross)


def build_inventory(raw_root, archive):
    raw_root, archive = Path(raw_root), Path(archive)
    if archive.stat().st_size != RAW_BYTES or sha256_file(archive) != RAW_SHA256:
        raise ValueError('Archive size or SHA-256 does not match pinned VIPSeg')
    members, split_bytes = {}, {}
    with tarfile.open(archive, 'r:') as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or name.parts[0] != 'VIPSeg':
                raise ValueError('Unsafe source member')
            if member.isdir():
                continue
            if not member.isfile() or member.name in members:
                raise ValueError('Special or duplicate source member')
            digest = hashlib.sha256()
            parts = [] if str(name) in {'VIPSeg/train.txt', 'VIPSeg/val.txt', 'VIPSeg/test.txt'} else None
            with tar.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                    if parts is not None:
                        parts.append(chunk)
            members[str(name)] = digest.hexdigest()
            if parts is not None:
                split_bytes[name.stem] = b''.join(parts)
    split_lists = {}
    for split in ('train', 'val', 'test'):
        data = (raw_root / (split + '.txt')).read_bytes()
        if data != split_bytes[split]:
            raise ValueError('Extracted split differs from verified archive')
        split_lists[split] = [line.strip() for line in data.decode().splitlines() if line.strip()]
    stems = {}
    for rows in split_lists.values():
        for source_id in rows:
            stems[source_id] = tuple([
                sorted([p.stem for p in (raw_root / directory / source_id).glob('*.' + suffix)], key=int)
                for directory, suffix in [('imgs', 'jpg'), ('panomasks', 'png')]
            ])
    candidates, excluded, cross = select_candidates(split_lists, stems)
    rows = []
    for index, candidate in enumerate(candidates):
        source_id = candidate['source_id']
        frames = []
        for stem in candidate['frame_stems']:
            frames.append({
                'stem': stem,
                'rgb_sha256': members[f'VIPSeg/imgs/{source_id}/{stem}.jpg'],
                'mask_sha256': members[f'VIPSeg/panomasks/{source_id}/{stem}.png'],
            })
        rows.append({'index': index, 'split': candidate['split'], 'source_id': source_id, 'frames': frames})
    if len(rows) != 3137 or sum(len(row['frames']) for row in rows) != 74787:
        raise ValueError('Fixed release candidate census differs from verified preflight')
    return {
        'schema': 'task575-source-inventory/1',
        'source': {'uri': RAW_URI, 'version_id': RAW_VERSION, 'sha256': RAW_SHA256, 'bytes': RAW_BYTES},
        'cross_split_groups': cross, 'excluded': excluded, 'candidates': rows,
    }


def load_inventory(path):
    if sha256_file(path) != INVENTORY_SHA256:
        raise ValueError('Source inventory bytes differ from the verified fixed-release census')
    inventory = json.loads(Path(path).read_text())
    expected = {'uri': RAW_URI, 'version_id': RAW_VERSION, 'sha256': RAW_SHA256, 'bytes': RAW_BYTES}
    if inventory.get('schema') != 'task575-source-inventory/1' or inventory.get('source') != expected:
        raise ValueError('Unbound source inventory')
    rows = inventory['candidates']
    if len(rows) != 3137 or sum(len(r['frames']) for r in rows) != 74787:
        raise ValueError('Invalid candidate census')
    previous = None
    cross = set(inventory['cross_split_groups'])
    if cross != {'7wOrT_feKvA', '_qxxSOgqMpc', '5AyLS8yZTCs', 'CIdVW7AOvx4'}:
        raise ValueError('Fixed release source-group quarantine differs')
    for index, row in enumerate(rows):
        if row['index'] != index or row['split'] not in {'train', 'val'}:
            raise ValueError('Invalid global index or split')
        key = (0 if row['split'] == 'train' else 1, row['source_id'])
        if previous is not None and key <= previous:
            raise ValueError('Candidate order or uniqueness violation')
        previous = key
        if source_group(row['source_id']) in cross:
            raise ValueError('Cross-split source entered eligible candidates')
        stems = [frame['stem'] for frame in row['frames']]
        if not stems or any(not re.fullmatch(r'[0-9]{8}', stem) for stem in stems):
            raise ValueError('Invalid frame stems')
        if any(int(b) - int(a) != 3 for a, b in zip(stems, stems[1:])):
            raise ValueError('Invalid candidate cadence')
        for frame in row['frames']:
            for field in ('rgb_sha256', 'mask_sha256'):
                if not re.fullmatch(r'[0-9a-f]{64}', frame[field]):
                    raise ValueError('Missing source member checksum')
    return inventory
