#!/usr/bin/env python3
"""Generate first N pinned candidates; verify and skip exact existing samples."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.pipeline import generate_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-samples', type=int)
    args = parser.parse_args()
    repo = TASK_ROOT.parents[2]
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain']).strip():
        raise RuntimeError('formal generation requires a clean worktree')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    candidates = json.loads((TASK_ROOT / 'reference/real-source-manifest.json').read_text())['candidates']
    count = len(candidates) if args.num_samples is None else args.num_samples
    if not 1 <= count <= len(candidates):
        parser.error('--num-samples must be between 1 and the candidate count')
    for candidate in candidates[:count]:
        print(generate_candidate(candidate, args.source_root, args.output_dir, commit), flush=True)


if __name__ == '__main__':
    main()
