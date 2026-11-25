#!/usr/bin/env python3
"""Reproduce the complete offline query-quality scope from exact cached Raw labels."""
import argparse
import collections
import json
from pathlib import Path
import sys
import uuid
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from pipeline.source import Source
from pipeline.tracks import annotation_arrays, visible_window
from pipeline.query_quality import curate_queries, QUALITY_CONTRACT, region_spec, curation_bindings
from pipeline.util import sha256, identity, write_json_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-cache', type=Path, required=True)
    p.add_argument('--archive-root', type=Path, required=True)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refuse to replace an existing scope report')
    source = Source(args.source_cache, args.archive_root, quality_scope_path=None)
    groups = collections.defaultdict(list)
    for candidate in source.catalog:
        if region_spec(candidate) is not None:
            groups[(candidate['split'], candidate['sequence'])].append(candidate)
    rows, proof = [], []
    for (split, sequence), candidates in groups.items():
        index = source.indices[split][sequence]
        annotation = index['annotation'][0]
        path = args.annotations / split / (sequence + '-' + Path(annotation['member']).name)
        if not path.is_file() or sha256(path) != annotation['sha256']:
            raise ValueError('publisher annotation SHA mismatch: ' + str(path))
        with annotation_arrays(path, args.scratch / uuid.uuid4().hex, include_motion=True) as data:
            for candidate in candidates:
                if region_spec(candidate)['annotation_sha256'] != annotation['sha256']:
                    raise ValueError('manual region source annotation binding mismatch')
                xy, mask = visible_window(data, candidate['start'], *index['sizes'][0])
                start = candidate['start']
                decision = curate_queries(xy, mask, index['sizes'][0], candidate=candidate,
                    world_xyz=data['trajs_3d'][start:start + 81],
                    first_intrinsics=data['intrinsics'][start], first_extrinsics=data['extrinsics'][start])
                rows.append({'sample_id': candidate['sample_id'], 'split': split,
                             'sequence': sequence, 'start': candidate['start'], **decision})
        proof.append({'split': split, 'sequence': sequence,
                      'annotation_sha256': annotation['sha256'], 'windows': len(candidates)})
        print(json.dumps(proof[-1]), flush=True)
    decisions = {row['sample_id']: row for row in rows}
    scoped_count = len(rows)
    rows = [decisions.get(c['sample_id'], {**{k: c[k] for k in ('sample_id', 'split', 'sequence', 'start')},
            'accepted': False, 'reason': 'outside_manual_subject_scope', 'eligible_tracks': 0}) for c in source.catalog]
    result = {'schema': 'task492-query-quality-scope/1', 'complete': True,
              'source_inventory_sha256': source.inventory_digest,
              'quality_contract': QUALITY_CONTRACT,
              'quality_code_sha256': sha256(ROOT / 'src/pipeline/query_quality.py'),
              'curation_bindings': curation_bindings(),
              'manually_scoped_window_count': scoped_count,
              'outside_manual_scope_count': len(rows) - scoped_count,
              'source_window_count': len(source.catalog),
              'accepted_count': sum(row['accepted'] for row in rows),
              'annotation_checks': proof, 'windows': rows}
    result['scope_digest'] = identity(result)
    write_json_new(args.output, result)
    print(json.dumps({'accepted': result['accepted_count'], 'scope_digest': result['scope_digest']}))


if __name__ == '__main__':
    main()
