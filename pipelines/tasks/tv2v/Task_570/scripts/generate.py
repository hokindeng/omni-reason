#!/usr/bin/env python3
"""Generate on EC2; publishing and human/merge authority remain workflow-owned."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import generate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int)
    parser.add_argument('--candidate-ids', help='Comma-separated canonical IDs for representative Validation')
    parser.add_argument('--stage', choices=['development', 'validation', 'full'], default='validation')
    parser.add_argument('--raw-dir', default=os.environ.get('TASK570_RAW_DIR'))
    parser.add_argument('--output-dir', default=os.environ.get('TASK570_OUTPUT_DIR'))
    parser.add_argument('--report-dir', default=os.environ.get('TASK570_REPORT_DIR'))
    parser.add_argument('--merged-generation-commit')
    args = parser.parse_args()
    for name in ['raw_dir', 'output_dir', 'report_dir']:
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' or its TASK570 environment variable is required')
    if args.candidate_ids is not None:
        try:
            args.candidate_ids = [int(x) for x in args.candidate_ids.split(',')]
        except ValueError:
            parser.error('candidate IDs must be comma-separated integers')
    if args.stage == 'full' and not args.merged_generation_commit:
        parser.error('Full requires the externally verified merged Gate B commit and workflow authorization')
    generate(**vars(args))

if __name__ == '__main__':
    main()
