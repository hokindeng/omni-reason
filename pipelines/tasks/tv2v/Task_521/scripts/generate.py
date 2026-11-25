#!/usr/bin/env python3
"""Shared source census, inventory freeze, and generation entry point."""
import argparse
import json
import os
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.intphys_source import census
from src.pipeline.inventory import freeze
from src.pipeline.pipeline import generate


def environment_flag(name):
    value = os.getenv(name, '0')
    if value not in ('0', '1'):
        raise ValueError(name + ' must be exactly 0 or 1')
    return value == '1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('census', 'freeze', 'freeze-shard', 'generate'), default='generate')
    p.add_argument('--archive', type=Path)
    p.add_argument('--source-dir', type=Path, default=Path(os.getenv('TASK521_SOURCE_ROOT', '__OMNI_TASK521_WORKSPACE__/source')))
    p.add_argument('--census-dir', type=Path, default=Path('__OMNI_TASK521_WORKSPACE__/evidence/census'))
    p.add_argument('--raw-receipt-dir', type=Path, default=Path('__OMNI_TASK521_WORKSPACE__/evidence/raw-receipts'))
    p.add_argument('--inventory', type=Path, default=Path('__OMNI_TASK521_WORKSPACE__/evidence/source-inventory.json'))
    p.add_argument('--output-dir', type=Path, default=Path('__OMNI_TASK521_WORKSPACE__/output'))
    p.add_argument('--audit-dir', type=Path, default=Path('__OMNI_TASK521_WORKSPACE__/evidence/sample-qc'))
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--num-samples', type=int)
    selection.add_argument('--scene-id', action='append')
    p.add_argument('--jobs', type=int, choices=(1, 2), default=1)
    p.add_argument('--s3-prefix', default=os.getenv('TASK521_OUTPUT_S3_PREFIX'),
                   help='Exact run-scoped Validation or later authorized canonical Final URI; defaults to TASK521_OUTPUT_S3_PREFIX')
    p.add_argument('--release-source-cache', action='store_true',
                   default=environment_flag('TASK521_RELEASE_SOURCE_CACHE'))
    p.add_argument('--release-published-samples', action='store_true',
                   default=environment_flag('TASK521_RELEASE_PUBLISHED_SAMPLES'))
    p.add_argument('--physical-rehearsal', action='store_true', help='One complete physical shard, at most eight scenes; not formal Gate B or Full')
    args = p.parse_args()
    if args.mode == 'census':
        if args.archive is None:
            p.error('--mode census requires --archive')
        census(args.archive, args.census_dir, args.jobs)
    elif args.mode == 'freeze':
        print(json.dumps(freeze(args.census_dir, args.raw_receipt_dir, args.inventory)))
    elif args.mode == 'freeze-shard':
        if args.archive is None or args.inventory == Path('__OMNI_TASK521_WORKSPACE__/evidence/source-inventory.json'):
            p.error('freeze-shard requires --archive and an explicit separate --inventory path')
        print(json.dumps(freeze(args.census_dir, args.raw_receipt_dir, args.inventory, args.archive.name)))
    else:
        print(json.dumps(generate(TASK_ROOT.parents[2], args.inventory, args.source_dir,
                                  args.output_dir, args.audit_dir, args.num_samples,
                                  args.scene_id, args.jobs, args.s3_prefix,
                                  args.release_source_cache, args.release_published_samples,
                                  args.physical_rehearsal), indent=2))


if __name__ == '__main__':
    main()
