#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import generate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--publish-prefix")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if (args.selection is None) == (args.num_samples is None):
        raise SystemExit("provide exactly one of --selection or --num-samples")
    if args.selection:
        payload = json.loads(args.selection.read_text(encoding="utf-8"))
        ordinals = [int(item) for item in payload["ordinals"]]
        motion_policy = payload.get("motion_screen")
    else:
        if args.num_samples is None or args.num_samples < 1:
            raise SystemExit("--num-samples must be positive")
        ordinals = list(range(args.num_samples))
        motion_policy = None
    report = generate(
        args.manifest,
        args.output_dir,
        args.cache_dir,
        args.commit,
        ordinals,
        args.publish_prefix,
        motion_policy,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
