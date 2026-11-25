#!/usr/bin/env python3
"""Generate the frozen deterministic selection; no S3 publication is implicit."""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate
from src.pipeline.source import Source
from core.base import resolve_clean_commit


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=positive)
    parser.add_argument('--year', type=int, choices=range(2010, 2021))
    parser.add_argument('--sample-id', action='append')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--source-lock', type=Path, default=TASK_ROOT / 'source_lock.json')
    parser.add_argument('--cache-dir', type=Path, default=Path('/opt/task493/generation-cache'))
    parser.add_argument('--cache-gib', type=int, default=12)
    parser.add_argument('--output', type=Path, default=Path('/opt/task493/generated/validation'))
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    resolve_clean_commit(TASK_ROOT.parents[2])
    source = Source(args.source_lock, args.cache_dir, args.cache_gib)
    report = generate(source, TASK_ROOT.parents[2], args.output, args.num_samples,
                      args.year, args.sample_id, args.workers)
    report_path = args.report or args.output / '.runs' / (
        dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'report': str(report_path), 'created': report['created'],
                      'skipped': report['skipped']}))


if __name__ == '__main__':
    main()
