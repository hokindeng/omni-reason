#!/usr/bin/env python3
"""Standard local generation entry point; cloud publication is separate."""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import run

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--num-samples', type=int, default=None)
    p.add_argument('--selection', choices=('all', 'gate-b'), default='all')
    p.add_argument('--cache-dir', default=None)
    p.add_argument('--output-dir', default=None)
    args = p.parse_args()
    if args.num_samples is not None and args.num_samples <= 0: p.error('--num-samples must be positive')
    run(args)
if __name__ == '__main__': main()
