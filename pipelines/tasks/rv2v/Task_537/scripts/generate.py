#!/usr/bin/env python3
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import generate

parser = argparse.ArgumentParser()
parser.add_argument('--archive-root', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--trajectory', default='P000')
parser.add_argument('--start', type=int, default=0)
parser.add_argument('--length', type=int, default=16)
parser.add_argument('--sample-index', type=int)
parser.add_argument('--pipeline-commit', required=True)
args = parser.parse_args()
print(json.dumps({'sample_id': generate(args.archive_root, args.output_dir, args.trajectory, args.start, args.length, args.pipeline_commit, args.sample_index)}, indent=2))
