#!/usr/bin/env python3
"""Build an immutable checksum-bound source census on the authorized EC2."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.source import build_inventory, sha256_file, write_new_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-root', required=True)
parser.add_argument('--archive', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
inventory = build_inventory(args.raw_root, args.archive)
write_new_json(args.output, inventory)
print({'candidates': len(inventory['candidates']), 'inventory_sha256': sha256_file(args.output)})
