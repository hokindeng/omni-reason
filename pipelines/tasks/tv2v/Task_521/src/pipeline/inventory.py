"""Freeze a global source inventory only after all four complete censuses.

This source-admission utility performs no media generation or S3 writes.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .intphys_source import ARCHIVES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(census_dir, receipt_dir, destination, physical_shard=None):
    if destination.exists():
        raise ValueError('inventory destination occupied; never overwrite')
    sources = []
    rows = []
    if physical_shard is not None and physical_shard not in ARCHIVES:
        raise ValueError('unknown physical source shard')
    selected_archives = ARCHIVES if physical_shard is None else {physical_shard: ARCHIVES[physical_shard]}
    for archive, (size, md5) in sorted(selected_archives.items()):
        census_path = census_dir / (archive + '.census.jsonl')
        summary = json.loads((census_dir / (archive + '.summary.json')).read_text())
        if summary['bytes'] != size or summary['md5'] != md5:
            raise ValueError('publisher identity mismatch: ' + archive)
        if digest(census_path) != summary['census_sha256']:
            raise ValueError('census digest mismatch: ' + archive)
        receipts = [json.loads(p.read_text()) for p in sorted(receipt_dir.glob(archive + '.raw-readback-*.json'))]
        if not receipts:
            raise ValueError('missing versioned Raw readback: ' + archive)
        identities = {(r['uri'], r['version_id'], r['sha256']) for r in receipts}
        if len(identities) != 1:
            raise ValueError('Raw identity drift: ' + archive)
        for receipt in receipts:
            if (receipt['readback_bytes'] != size or receipt['readback_sha256'] != summary['sha256']
                    or receipt['sha256'] != summary['sha256'] or not receipt['version_id']
                    or receipt['version_id'] == 'null' or receipt['archive'] != archive
                    or receipt['bytes'] != size or receipt['md5'] != md5
                    or receipt['uri'] != 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_521_synthetic_physics_rgb_to_metric_depth_video_data-pipeline/' + archive):
                raise ValueError('Raw readback mismatch: ' + archive)
        archive_rows = [json.loads(line) for line in census_path.read_text().splitlines()]
        if (len(archive_rows) != summary['scenes']
                or sum(r['accepted'] for r in archive_rows) != summary['accepted']
                or any(r['archive'] != archive for r in archive_rows)):
            raise ValueError('census totals or archive mismatch: ' + archive)
        rows.extend(archive_rows)
        sources.append({key: receipts[-1][key] for key in
                        ('archive', 'uri', 'version_id', 'bytes', 'md5', 'sha256')}
                       | {'census_sha256': summary['census_sha256'],
                          'scenes': summary['scenes'], 'accepted_before_global_dedup': summary['accepted']})

    ids = [row['scene_id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('repeated scene ID across physical archives; investigate source lineage')
    accepted, rejected, seen_rgb = [], [], {}
    for row in sorted(rows, key=lambda r: r['scene_id']):
        if not row['accepted']:
            rejected.append(row)
            continue
        previous = seen_rgb.get(row['rgb_sha256'])
        if previous is not None:
            if row['depth_mm_sha256'] != previous['depth_mm_sha256']:
                raise ValueError('identical RGB with conflicting depth: ' + row['scene_id'])
            rejected.append(dict(row, accepted=False, reasons=['duplicate_decoded_rgb_and_depth'],
                                 duplicate_of=previous['scene_id']))
            continue
        seen_rgb[row['rgb_sha256']] = row
        accepted.append(dict(row, sample_id='intphys_train_' + row['scene_id']))
    minimum = 1000 if physical_shard is None else 1
    if len(accepted) < minimum:
        raise ValueError(f'below minimum {minimum} after dedup: {len(accepted)}')
    report = {'schema': 'task521-source-inventory/1' if physical_shard is None else 'task521-physical-shard-inventory/1', 'sources': sources,
              'source_scenes': len(rows), 'accepted_count': len(accepted),
              'rejected_count': len(rejected),
              'rejection_reasons': dict(sorted(Counter(reason for row in rejected for reason in row['reasons']).items())),
              'order': 'scene_id ascending; one output per globally unique accepted source scene',
              'dedup_scope': 'exact decoded RGB and depth for selected frames 001..081 within the listed archives; no perceptual dedup claim; physical-shard inventories cannot establish all-source acceptance',
              'accepted': accepted, 'rejected': rejected}
    payload = (json.dumps(report, sort_keys=True, separators=(',', ':')) + '\n').encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as out:
        out.write(payload)
    return {'path': str(destination), 'sha256': hashlib.sha256(payload).hexdigest(),
            'accepted': len(accepted), 'rejected': len(rejected)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--census-dir', type=Path, required=True)
    parser.add_argument('--receipt-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.census_dir, args.receipt_dir, args.output)))
