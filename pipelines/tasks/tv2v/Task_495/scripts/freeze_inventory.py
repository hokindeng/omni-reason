#!/usr/bin/env python3
"""Deterministic whole-census deduplication; publisher split is never reassigned."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path

NAME = 'synthetic_room_camera_history_to_immediate_future_video'

def freeze(audit, output):
    reports = json.loads((audit / 'source-complete.json').read_text())
    records = []
    strata = {}
    for report in sorted(reports, key=lambda item: item['source']['name']):
        if 'census' not in report:
            continue
        census = report['census']
        content = (audit / census['inventory_file']).read_bytes()
        if hashlib.sha256(content).hexdigest() != census['inventory_sha256']:
            raise ValueError('Census digest mismatch')
        rows = [json.loads(line) for line in content.splitlines()]
        if len(rows) != census['records']:
            raise ValueError('Census count mismatch')
        offset = 0
        for index, row in enumerate(rows):
            if row['object'] != report['source']['name'] or row['record_index'] != index or row['offset'] != offset:
                raise ValueError('Noncontiguous census enumeration')
            offset += row['payload_bytes'] + 16
        if offset != report['raw']['bytes']:
            raise ValueError('Census does not exhaust the physical object')
        records.extend(rows)
        strata[report['source']['name']] = {'records': len(rows), 'accepted': 0, 'excluded': 0}
    if len(strata) != 4:
        raise ValueError('Four complete physical files required')
    split = lambda row: row['object'].split('/')[-1].split('.')[0]
    groups = collections.defaultdict(set)
    trajectories = collections.defaultdict(list)
    for row in records:
        if 'first_frame_sha256' in row:
            groups[row['first_frame_sha256']].add(split(row))
        if 'image_sha256' in row:
            trajectories[row['image_sha256']].append(row)
    conflicts = {key for key, values in groups.items() if len(values) > 1}
    kept = set()
    eligible, rejected = [], []
    reason_counts = collections.Counter()
    for row in records:
        reasons = list(row['reasons'])
        if row.get('first_frame_sha256') in conflicts:
            reasons.append('initial_frame_group_crosses_official_split')
        key = row.get('image_sha256')
        if not reasons and key in kept:
            reasons.append('exact_rgb_trajectory_duplicate')
        if reasons:
            rejected.append({'object': row['object'], 'record_index': row['record_index'], 'reasons': reasons})
            reason_counts.update(reasons)
            strata[row['object']]['excluded'] += 1
        else:
            kept.add(key)
            eligible.append(dict(row, sample_id='Task_495_' + NAME + f'_{len(eligible):09d}'))
            strata[row['object']]['accepted'] += 1
    if len(eligible) < 1000:
        raise ValueError('Insufficient valid nonduplicate pairs')
    if len({row['first_frame_sha256'] for row in eligible if split(row) == 'train'} & {row['first_frame_sha256'] for row in eligible if split(row) == 'test'}):
        raise ValueError('Split leakage survived exclusion')
    summary = {'source_records': len(records), 'eligible_count': len(eligible), 'rejected_count': len(rejected),
               'rejection_reasons_overlapping': dict(reason_counts), 'strata': strata,
               'exact_rgb_duplicate_groups': sum(len(values) > 1 for values in trajectories.values()),
               'exact_rgb_redundant_records': sum(len(values) - 1 for values in trajectories.values()),
               'cross_split_initial_frame_groups': len(conflicts),
               'initial_frame_group_limit': 'Identical initial pixels are a grouping proxy; no latent room seed is published.',
               'source_frames': len(records) * 256, 'candidate_pair_frames': len(records) * 162,
               'unused_tail_frames': len(records) * 94, 'windows_per_record': 1,
               'ordering': 'source object lexical order, then original record index; contiguous zero-based eligible IDs'}
    inventory = {'schema': 'task495-hamiltonian-inventory/1', 'summary': summary, 'sources': reports,
                 'records': records, 'eligible': eligible, 'rejected': rejected}
    output.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode(), compresslevel=6, mtime=0)
    (output / 'inventory.json.gz').write_bytes(packed)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    selectors = []
    criteria = [('minimum_visible_motion', lambda row: -min(row['motion_median'])),
                ('first_record', lambda row: -row['record_index']),
                ('minimum_contrast', lambda row: -min(row['contrast_median'])),
                ('maximum_visible_motion', lambda row: max(row['motion_median'])),
                ('minimum_spatial_structure', lambda row: -row['spatial_mae']),
                ('maximum_visible_motion', lambda row: max(row['motion_median'])),
                ('maximum_boundary_ratio', lambda row: row['boundary_to_typical_ratio']),
                ('last_record', lambda row: row['record_index'])]
    for index, name in enumerate(sorted(strata)):
        cohort = [row for row in eligible if row['object'] == name]
        for label, criterion in criteria[index * 2:index * 2 + 2]:
            selected = max((row for row in cohort if row['sample_id'] not in {s['sample_id'] for s in selectors}), key=criterion)
            selectors.append(dict(selected, selection_reason=label))
    (output / 'selection.json').write_text(json.dumps(selectors, indent=2) + '\n')
    (output / 'selectors.json').write_text(json.dumps([row['sample_id'] for row in selectors], indent=2) + '\n')
    print(json.dumps(dict(summary, inventory_sha256=hashlib.sha256(packed).hexdigest(), inventory_bytes=len(packed))))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.audit, args.output)
