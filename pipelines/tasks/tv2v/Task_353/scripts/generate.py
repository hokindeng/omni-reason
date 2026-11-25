#!/usr/bin/env python3
"""Generate deterministic Task_353 samples from retained Physion HDF5 members."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RenderConfig, SPLIT_ORDER  # noqa: E402
from src.pipeline.pipeline import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-inventory",
        type=Path,
        help="full archive member inventory used to preserve release-global split indices",
    )
    parser.add_argument("--split", action="append", choices=SPLIT_ORDER)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    splits = tuple(args.split or SPLIT_ORDER)
    result = run(
        raw_root=args.raw_root.resolve(),
        output_dir=args.output_dir.resolve(),
        splits=splits,
        num_samples=args.num_samples,
        config=RenderConfig(fps=args.fps),
        source_inventory=(
            args.source_inventory.resolve() if args.source_inventory is not None else None
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["results"]["generated"] + result["results"]["skipped-valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
