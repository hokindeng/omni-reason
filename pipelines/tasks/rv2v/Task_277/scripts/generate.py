#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sample import resolve_clean_commit
from src.pipeline import generate
from src.pipeline.config import GATE_A_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Task_277 multi-source RV2V Event-guided RGB continuation samples"
    )
    parser.add_argument("--gate-a-root", type=Path, default=GATE_A_ROOT)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--ordinals", help="comma-separated deterministic census ordinals"
    )
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--allow-remote-m3ed",
        action="store_true",
        help="engineering-only HTTPS range access for inventory-pinned M3ED demo sequences",
    )
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.allow_dirty:
        if not args.pipeline_commit:
            parser.error("--allow-dirty requires --pipeline-commit")
        commit = args.pipeline_commit
    else:
        commit = resolve_clean_commit(ROOT.parents[2])
        if args.pipeline_commit and args.pipeline_commit != commit:
            parser.error("--pipeline-commit differs from clean HEAD")
    ordinals = (
        [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    )
    result = generate(
        args.raw_root,
        args.output_dir,
        commit,
        args.num_samples,
        ordinals,
        args.work_root,
        args.gate_a_root,
        args.allow_remote_m3ed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
