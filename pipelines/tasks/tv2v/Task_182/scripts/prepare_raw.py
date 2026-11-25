#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import prepare_raw_cache


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download exact Task 182 Raw versions and extract MOSEv2 train."
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()
    result = prepare_raw_cache(args.cache_dir, args.raw_root, args.aws_profile)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
