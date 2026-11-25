#!/usr/bin/env python3
"""Generate first-N frozen candidates locally; cloud publication is separate."""
import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = TASK_ROOT.parents[2]
DEFAULT_WORK = REPOSITORY.parent / 'work/task697'
sys.dont_write_bytecode = True
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.pipeline import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--num-samples', type=int)
    selection.add_argument('--sample-indices', type=int, nargs='+', help='Bounded representative Validation; ascending one-based manifest indices, preserving canonical IDs')
    parser.add_argument('--cache-dir', type=Path, default=DEFAULT_WORK / 'cache')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_WORK / 'samples')
    parser.add_argument('--audit-path', type=Path, default=DEFAULT_WORK / 'audit.json')
    args = parser.parse_args()
    # The source checkout must remain clean: cache, output and audit are outside it.
    repository = REPOSITORY
    for path in [args.cache_dir, args.output_dir, args.audit_path]:
        if path.resolve().is_relative_to(repository.resolve()):
            parser.error('cache, output and audit must be outside the formal checkout')
    result = generate(repository, args.cache_dir, args.output_dir, args.num_samples, args.sample_indices)
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
