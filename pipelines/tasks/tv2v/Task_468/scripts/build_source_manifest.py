#!/usr/bin/env python3
"""Read-only source scan; create a local inventory without claiming S3 provenance."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.source import build_inventory, save_inventory


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-jpeg-decode", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists; use a new path")
    result = build_inventory(args.archive_root, full_jpeg_decode=args.full_jpeg_decode,
                             progress=lambda row: print(json.dumps(row), flush=True))
    save_inventory(args.output, result)
    print(json.dumps({"status": "LOCAL_SOURCE_INVENTORY_COMPLETE", "candidate_count": result["candidate_count"],
                      "counts_by_split": result["counts_by_split"], "complete_jpeg_decode": result["complete_jpeg_decode"],
                      "formal_raw_binding": False}), flush=True)


if __name__ == "__main__":
    main()
