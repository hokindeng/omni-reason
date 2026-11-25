#!/usr/bin/env python3
"""Render reproducible engineering comparisons; never publish into Final.

This preview starts from the frozen, already screened subject catalog. It does
not imply that unannotated source windows passed the moving-subject gate.
"""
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
from pipeline.query_variants import curate_variants, VARIANT_CONTRACT
from pipeline.render import render_pair, reference_bytes
from pipeline.config import PROMPT
from pipeline.util import sha256, identity, write_json_new


def base_windows(catalog):
    seen = set()
    for candidate in catalog:
        base = candidate.get('base_sample_id', candidate['sample_id'])
        if base in seen:
            continue
        seen.add(base)
        yield {**candidate, 'sample_id': base}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-sets', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--ffmpeg', type=Path, default=Path('/opt/task492-tools/ffmpeg'))
    parser.add_argument('--ffprobe', type=Path, default=Path('/opt/task492-tools/ffprobe'))
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError('preview output must be new; preserve previous results')
    if ROOT == args.output or ROOT in args.output.parents:
        raise ValueError('preview output must be outside the task directory')
    args.output.mkdir(parents=True)
    source = Source(args.source_cache, args.archive_root)
    groups = collections.defaultdict(list)
    for candidate in base_windows(source.catalog):
        groups[(candidate['split'], candidate['sequence'])].append(candidate)
    rows = []
    for split in ('train', 'val', 'test'):
        wanted = {seq for part, seq in groups if part == split}
        if not wanted:
            continue
        for sequence, sequence_root in source.groups(split, wanted):
            index = source.indices[split][sequence]
            annotation = sequence_root / index['annotation'][0]['member']
            with annotation_arrays(annotation, args.output / ('.scratch-' + uuid.uuid4().hex), include_motion=True) as data:
                for candidate in groups[(split, sequence)]:
                    start, size = candidate['start'], index['sizes'][0]
                    xy, mask = visible_window(data, start, *size)
                    decision = curate_variants(xy, mask, size, candidate=candidate,
                        world_xyz=data['trajs_3d'][start:start + 81], first_intrinsics=data['intrinsics'][start],
                        first_extrinsics=data['extrinsics'][start], max_sets=args.max_sets)
                    row = {**{k: candidate[k] for k in ('sample_id', 'split', 'sequence', 'start', 'group_id')}, **decision}
                    paths = [sequence_root / index['rgb'][str(i)] for i in range(start, start + 81)]
                    hashes = []
                    for variant in decision['variants']:
                        folder = args.output / (candidate['sample_id'] + '-q' + str(variant['variant_index']))
                        folder.mkdir()
                        ids = variant['selected_publisher_ids']
                        selected = {**candidate, 'selected_publisher_ids': ids,
                            'query_positions': (xy[0, ids] * [960 / size[0], 540 / size[1]]).tolist()}
                        (folder / 'reference.png').write_bytes(reference_bytes(paths[0], selected, size))
                        (folder / 'prompt.txt').write_text(PROMPT)
                        media = render_pair(paths, data, selected, size, folder, args.ffmpeg, args.ffprobe)
                        write_json_new(folder / 'selection.json', {
                            'kind': 'engineering-preview-not-formal-sample', 'source_group_id': candidate['group_id'],
                            'base_sample_id': candidate['sample_id'], 'split': split, 'sequence': sequence,
                            'start': start, 'annotation_sha256': index['annotation'][0]['sha256'],
                            'selection': variant, 'pair_checks': decision['pair_checks'], 'media': media})
                        hashes.append(sha256(folder / 'input_video.mp4'))
                    if len(set(hashes)) != 1:
                        raise ValueError('query variants must have exactly the same input video')
                    row['input_sha256'] = hashes[0]
                    rows.append(row)
                    print(json.dumps({'sample_id': candidate['sample_id'], 'variant_count': decision['variant_count']}), flush=True)
    report = {'schema': 'task492-query-variant-preview/1', 'contract': VARIANT_CONTRACT,
        'source_inventory_digest': source.inventory_digest, 'algorithm_sha256': sha256(ROOT / 'src/pipeline/query_variants.py'),
        'source_scope': 'frozen manually screened subject catalog only', 'base_window_count': len(rows),
        'sample_count': sum(r['variant_count'] for r in rows), 'rows': rows,
        'passed': all(check['passed'] for row in rows for check in row['pair_checks'])}
    report['digest'] = identity(report)
    write_json_new(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
