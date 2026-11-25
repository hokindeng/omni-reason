#!/usr/bin/env python3
"""Audit the exact Task 108 population through the production RVM frame renderer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.generate import candidate_config_paths, load_config, resolve_gt_path
from src.pipeline.pipeline import TaskPipeline
from src.pipeline.renderability import run_renderability_audit, write_report_atomic


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a resumable full-population Task 108 RVM renderability audit"
    )
    parser.add_argument("--population-audit", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PIPELINE_ROOT / "config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sample-number",
        action="append",
        type=positive_int,
        dest="sample_numbers",
        help="Audit one exact sample number; repeat only for smoke checks",
    )
    args = parser.parse_args()

    pinned_configs = [
        load_config(path) for path in candidate_config_paths(args.config)
    ]
    pipeline = TaskPipeline(
        {
            "raw_root": args.raw_root,
            "config": args.config,
            "local_only": True,
        }
    )
    population_report = json.loads(
        args.population_audit.read_text(encoding="utf-8")
    )
    pipeline.ensure_raw(pinned_configs[0])
    gt_path = resolve_gt_path(args.raw_root, "train")
    if (
        pipeline._sha256_file(gt_path)
        != population_report["groundtruth"]["sha256"]
    ):
        raise ValueError("Population audit ground-truth SHA-256 does not match Raw")

    report = run_renderability_audit(
        population_audit=args.population_audit,
        pinned_configs=pinned_configs,
        raw_root=args.raw_root,
        output=args.output,
        ensure_raw=pipeline.ensure_raw,
        sample_numbers=args.sample_numbers,
    )
    write_report_atomic(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
