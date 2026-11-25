#!/usr/bin/env python3
"""Generate canonical local candidates from verified cache at clean exact HEAD."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
REPO = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))
from core.io import clean_commit
from src.pipeline import generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--num-samples', type=int)
    p.add_argument('--catalog', choices=('validation','hela-census','expanded-validation','expanded-census'), default='validation',
                   help='Frozen local selection; neither option uploads or authorizes Full')
    p.add_argument('--expected-commit')
    args = p.parse_args()
    commit = clean_commit(REPO)
    if args.expected_commit and args.expected_commit != commit:
        raise ValueError('Requested producing commit differs from clean HEAD')
    output = args.output.absolute()
    if output.resolve().is_relative_to(REPO.resolve()):
        raise ValueError('Store generated media outside the producing worktree')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.task530-generation.lock'
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.catalog.startswith('expanded-'):
            from src.multisource import generate as generate_expanded
            result = generate_expanded(TASK_ROOT, args.source_cache, output, commit, args.num_samples, args.catalog)
        else:
            result = generate(TASK_ROOT, args.source_cache, output, commit, args.num_samples, args.catalog)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
